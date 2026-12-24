/*
   This file is part of term-video.

   term-video is free software: you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   term-video is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with term-video.  If not, see <https://www.gnu.org/licenses/>.
*/

use clap::{Parser, ValueEnum};
use std::{
    io::{self, BufReader, Read, Write},
    process::{exit, Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

/// 记录终端是否处于播放态，确保恢复动作幂等
static TERMINAL_DIRTY: AtomicBool = AtomicBool::new(false);
/// 记录用户是否触发中断，供播放循环和解码线程尽快退出
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
/// 预解码帧缓冲上限，约 2 秒 120fps 帧量以平滑解码抖动
const PREFETCH_FRAMES: usize = 240; // 2s @ 120fps
/// 灰度值到 ASCII 字符的查找表
const LUMA_LUT: [u8; 256] = build_luma_lut();
/// 灰度值到 ANSI 256 色 26 级标准灰阶色号的查找表
const GRAY256_LUT: [u8; 256] = build_gray256_lut();
/// 单个终端字符格的典型高宽比（高度约为宽度的 2 倍）
const CELL_HEIGHT_TO_WIDTH: f64 = 2.0; // 等宽字体近似 1:2 网格
/// 格内灰度极差低于此阈值时按纯色处理，滤除压缩噪点并省带宽
const FLAT_CELL_TOLERANCE: u8 = 6; // 灰度极差阈值
/// ANSI 256 色纯黑与纯白色号
const ANSI_BLACK: u8 = 16; // RGB(0,0,0)
const ANSI_WHITE: u8 = 231; // RGB(255,255,255)
/// 2x2 四分块对称归一后的 8 个基本平面标准块字符（0 个非 BMP 字符）
const QUADRANT_CHARS: [char; 8] = [' ', '\u{2598}', '\u{259D}', '\u{2580}', '\u{2596}', '\u{258C}', '\u{259E}', '\u{259B}'];

/// 终端渲染模式，控制每字符格的子像素密度与字符集
#[derive(Copy, Clone, ValueEnum)]
enum RenderMode {
    /// 2x2 基本平面四分块配 26 级灰度（兼顾清晰度与 Rex 高帧率流畅度）
    Quadrant,
    /// 1x2 基本平面半块配 26 级灰度
    Half,
    /// 2x3 扩展六分块配 26 级灰度（含非 BMP 字符）
    Sextant,
    /// 1x1 经典纯 ASCII 字符
    Ascii,
}

impl RenderMode {
    /// 返回单个终端字符格在横纵方向承载的子像素数
    fn subpixel_scale(self) -> (u32, u32) {
        match self {
            RenderMode::Quadrant => (2, 2),
            RenderMode::Half => (1, 2),
            RenderMode::Sextant => (2, 3),
            RenderMode::Ascii => (1, 1),
        }
    }
}

/// 视频流基础元数据，由 ffprobe 一次性读取
struct VideoMeta {
    width: u32,
    height: u32,
    fps: f64,
}

/// 画面在终端网格内的排版区域
#[derive(Copy, Clone)]
struct CanvasLayout {
    cols: usize,
    rows: usize,
    offset_col: usize,
    offset_row: usize,
}

/// 终端单个字符格的展示状态，用于帧间单元格级增量比对
#[derive(Copy, Clone, PartialEq, Eq)]
struct Cell {
    ch: char,
    fg: u8,
    bg: u8,
}

/// 守护终端播放状态，在正常退出、中断或异常时恢复现场
struct TerminalGuard;

impl TerminalGuard {
    /// 切到备用屏并铺纯黑底、隐藏光标、关闭自动换行，适配 Rex 渲染并保护原屏历史
    fn enter() -> Self {
        {
            let mut out = io::stdout();
            // 启用备用屏、设纯黑背景并清屏、隐藏光标、关闭自动换行
            let _ = write!(out, "\x1B[?1049h\x1B[48;5;16m\x1B[2J\x1B[H\x1B[?25l\x1B[?7l");
            let _ = out.flush();
        }
        TERMINAL_DIRTY.store(true, Ordering::SeqCst);
        install_emergency_restore_hooks();
        TerminalGuard
    }

    /// 复位颜色、关闭同步输出并恢复光标、自动换行和主屏幕，多次调用安全
    fn restore() {
        if !TERMINAL_DIRTY.swap(false, Ordering::SeqCst) {
            return;
        }
        let mut out = io::stdout();
        // 先复位颜色并结束同步输出，再恢复自动换行、光标并退回主屏
        let _ = write!(out, "\x1B[0m\x1B[?2026l\x1B[?7h\x1B[?25h\x1B[?1049l");
        let _ = out.flush();
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        Self::restore();
    }
}

/// 注册中断和异常钩子，确保退出时总能还原终端状态
fn install_emergency_restore_hooks() {
    // 首次 Ctrl+C 通知主循环优雅收尾；二次按压直接恢复终端并退出
    let _ = ctrlc::set_handler(|| {
        if STOP_REQUESTED.swap(true, Ordering::SeqCst) {
            TerminalGuard::restore();
            exit(130); // 128 + SIGINT
        }
    });

    // 发生 panic 时在打印错误前先还原终端
    static PANIC_HOOK_INSTALLED: AtomicBool = AtomicBool::new(false);
    if !PANIC_HOOK_INSTALLED.swap(true, Ordering::SeqCst) {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            TerminalGuard::restore();
            previous(info);
        }));
    }
}

/// 命令行参数定义
#[derive(Parser)]
#[command(version = "0.4.0", author = "Pascal Puffke <pascal@pascalpuffke.de>")]
struct Opts {
    /// 保留旧参数以兼容既有命令调用，管道模式不再落盘写缓存
    #[arg(short, long, help = "Deprecated: frames are streamed via ffmpeg pipe")]
    cache: Option<String>,
    /// 输入视频文件路径，供解码和探测元数据使用
    #[arg(
        short,
        long,
        help = "Input video file, can be any format as long as it's supported by ffmpeg."
    )]
    input: String,
    /// 播放列数，缺省按终端尺寸和视频比例自动计算
    #[arg(
        short,
        long,
        help = "Horizontal playback resolution [default: fit terminal width]"
    )]
    width: Option<u32>,
    /// 播放行数，缺省按终端尺寸和视频比例自动计算
    #[arg(
        short,
        long,
        help = "Vertical playback resolution [default: fit terminal height]"
    )]
    height: Option<u32>,
    /// 目标播放帧率，缺省读取视频自身帧率
    #[arg(
        short,
        long,
        help = "Playback frame rate [default: input video FPS, or 30 should ffprobe fail]"
    )]
    fps: Option<f64>,
    /// 渲染模式，默认使用 2x2 标准四分块以在 Rex 下兼顾高清晰度与 120fps 流畅度
    #[arg(short, long, value_enum, default_value_t = RenderMode::Quadrant)]
    mode: RenderMode,
    /// 强行铺满终端窗口而不保持视频原始宽高比
    #[arg(long, default_value_t = false)]
    stretch: bool,
}

/// 解析参数、计算画布排版、启动流式解码并按目标帧率播放
fn main() {
    let opts = Opts::parse();
    // 一次性探测视频原始宽高和标称帧率
    let meta = probe_video_meta(&opts.input);
    let fps = opts
        .fps
        .filter(|v| *v > 0.0)
        .unwrap_or_else(|| meta.as_ref().map(|m| m.fps).unwrap_or(30.0));

    // 根据终端尺寸、视频比例与是否拉伸，计算字符网格和居中偏移
    let term_dim = term_size::dimensions().unwrap_or((80, 24));
    let layout = compute_layout(
        term_dim.0 as u32,
        term_dim.1 as u32,
        opts.width,
        opts.height,
        meta.as_ref(),
        opts.stretch,
    );

    // 按模式对应的子像素倍率计算 ffmpeg 缩放输出尺寸
    let (sx, sy) = opts.mode.subpixel_scale();
    let pix_w = layout.cols as u32 * sx;
    let pix_h = layout.rows as u32 * sy;

    // 启动后台线程：从 ffmpeg 管道读灰度帧并转换为字符格数组送入缓冲通道
    let (tx, rx) = mpsc::sync_channel::<Vec<Cell>>(PREFETCH_FRAMES);
    let child = spawn_ffmpeg_decoder(&opts.input, pix_w, pix_h);
    let mode = opts.mode;
    let decoder = thread::spawn(move || decode_cells(child, layout, mode, tx));

    // 主线程接管终端并按精确时钟执行单元格级增量渲染
    play_stream(rx, layout, fps);

    // 通知后台线程结束并回收 ffmpeg 子进程
    STOP_REQUESTED.store(true, Ordering::SeqCst);
    let _ = decoder.join();
}

/// 根据终端大小和视频宽高比算出居中显示的字符区域，避免画面拉伸变形
fn compute_layout(
    term_w: u32,
    term_h: u32,
    req_w: Option<u32>,
    req_h: Option<u32>,
    meta: Option<&VideoMeta>,
    stretch: bool,
) -> CanvasLayout {
    let max_cols = req_w.unwrap_or(term_w).max(1);
    let max_rows = req_h.unwrap_or(term_h).max(1);

    // 用户指定拉伸、显式给出宽高或缺少视频元数据，直接铺满目标区域
    let (cols, rows) = if stretch || (req_w.is_some() && req_h.is_some()) {
        (max_cols, max_rows)
    } else if let Some(m) = meta {
        let video_aspect = m.width as f64 / m.height as f64;
        // 字符格高约为宽的 2 倍，物理宽高比 = cols / (rows * 2)
        let target_cols_for_h = (max_rows as f64 * CELL_HEIGHT_TO_WIDTH * video_aspect).round();
        if target_cols_for_h <= max_cols as f64 {
            ((target_cols_for_h as u32).max(1), max_rows)
        } else {
            let target_rows_for_w =
                (max_cols as f64 / (CELL_HEIGHT_TO_WIDTH * video_aspect)).round();
            (max_cols, (target_rows_for_w as u32).max(1))
        }
    } else {
        (max_cols, max_rows)
    };

    // 仅在自动适配终端时居中放置，显式指定尺寸时从左上角绘制
    let offset_col = if req_w.is_none() {
        (term_w.saturating_sub(cols) / 2) as usize
    } else {
        0
    };
    let offset_row = if req_h.is_none() {
        (term_h.saturating_sub(rows) / 2) as usize
    } else {
        0
    };

    CanvasLayout {
        cols: cols as usize,
        rows: rows as usize,
        offset_col,
        offset_row,
    }
}

/// 拉起 ffmpeg 子进程并将视频用 Lanczos 缩放为单通道灰度裸流输出到管道
fn spawn_ffmpeg_decoder(file_name: &str, width: u32, height: u32) -> Child {
    Command::new("ffmpeg")
        .args([
            "-loglevel",
            "error",
            "-i",
            file_name,
            "-an",
            "-vf",
            &format!("scale={}:{}:flags=lanczos", width, height),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap_or_else(|e| {
            eprintln!("Failed to execute ffmpeg - do you have it installed? {}", e);
            exit(1);
        })
}

/// 从 ffmpeg 管道读取灰度帧，在后台线程转换为字符格网格后推入队列
fn decode_cells(
    mut child: Child,
    layout: CanvasLayout,
    mode: RenderMode,
    tx: mpsc::SyncSender<Vec<Cell>>,
) {
    let (sx, sy) = mode.subpixel_scale();
    let pix_w = layout.cols * sx as usize;
    let pix_h = layout.rows * sy as usize;
    let frame_size = pix_w * pix_h;

    // 复用读入缓冲，并为管道套大缓冲以减少系统调用
    let stdout = child.stdout.take().expect("ffmpeg stdout pipe missing");
    let mut reader = BufReader::with_capacity(frame_size.max(65536) * 4, stdout);
    let mut raw = vec![0u8; frame_size];

    loop {
        if STOP_REQUESTED.load(Ordering::Relaxed) {
            break;
        }
        // 完整读入一帧灰度像素，到达流末尾或读错即停止
        if reader.read_exact(&mut raw).is_err() {
            break;
        }
        // 按渲染模式将灰度图像转换为终端字符格数组
        let cells = match mode {
            RenderMode::Quadrant => build_quadrant_cells(&raw, layout.cols, layout.rows),
            RenderMode::Half => build_half_cells(&raw, layout.cols, layout.rows),
            RenderMode::Sextant => build_sextant_cells(&raw, layout.cols, layout.rows),
            RenderMode::Ascii => build_ascii_cells(&raw, layout.cols, layout.rows),
        };
        if tx.send(cells).is_err() {
            break;
        }
    }

    // 确保回收 ffmpeg 子进程，防止中途退出遗留后台进程
    let _ = child.kill();
    let _ = child.wait();
}

/// 探测输入视频的原始分辨率和标称帧率
fn probe_video_meta(video: &str) -> Option<VideoMeta> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video,
        ])
        .output()
        .ok()?;

    let text = String::from_utf8(out.stdout).ok()?;
    let mut lines = text.lines();
    let width = lines.next()?.trim().parse::<u32>().ok()?;
    let height = lines.next()?.trim().parse::<u32>().ok()?;
    let fps_str = lines.next()?.trim();
    let (num, den) = fps_str.split_once('/')?;
    let num = num.parse::<f64>().ok()?;
    let den = den.parse::<f64>().ok()?;
    if width == 0 || height == 0 || num <= 0.0 || den <= 0.0 {
        return None;
    }

    Some(VideoMeta {
        width,
        height,
        fps: num / den,
    })
}

/// 将灰度帧转换为 2x2 基本平面四分块网格（仅使用 8 个标准 BMP 块字形）
fn build_quadrant_cells(raw: &[u8], cols: usize, rows: usize) -> Vec<Cell> {
    let pix_w = cols * 2;
    let mut cells = Vec::with_capacity(cols * rows);

    for r in 0..rows {
        let y0 = (r * 2) * pix_w;
        let y1 = (r * 2 + 1) * pix_w;
        for c in 0..cols {
            let x = c * 2;
            let p = [raw[y0 + x], raw[y0 + x + 1], raw[y1 + x], raw[y1 + x + 1]];
            cells.push(cluster_quadrant_cell(p));
        }
    }

    cells
}

/// 对四分块内 4 个灰度像素做全局最优 1D 二聚类，并对称归一到 8 个标准块字形
#[inline]
fn cluster_quadrant_cell(p: [u8; 4]) -> Cell {
    // 统计极值与总和，极差很小时直接合并为纯色空格
    let mut min_v = p[0];
    let mut max_v = p[0];
    let mut sum: u32 = p[0] as u32;
    for &v in &p[1..] {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        sum += v as u32;
    }
    if max_v - min_v <= FLAT_CELL_TOLERANCE {
        let bg = GRAY256_LUT[((sum + 2) / 4) as usize];
        return Cell { ch: ' ', fg: 0, bg };
    }

    // 对 4 个像素排序并在 3 个切分点中找组内方差最小的阈值
    let mut sorted = p;
    sorted.sort_unstable();

    // 各切分权重满足 12 / (k * (4 - k))，用纯整数避免浮点运算
    const INV_WEIGHTS: [u64; 3] = [4, 3, 4]; // 12 / [3, 4, 3]
    let total = sum as u64;
    let mut sum_lo: u64 = 0;
    let mut best_k: usize = 1;
    let mut best_score: u64 = 0;

    for k in 1..4 {
        sum_lo += sorted[k - 1] as u64;
        if sorted[k - 1] == sorted[k] {
            continue;
        }
        let sum_hi = total - sum_lo;
        let k64 = k as u64;
        let score = (sum_lo * sum_lo * (4 - k64) + sum_hi * sum_hi * k64) * INV_WEIGHTS[k - 1];
        if score > best_score {
            best_score = score;
            best_k = k;
        }
    }

    // 生成 4 位位图并计算暗组（背景）与亮组（前景）映射色号
    let thresh = sorted[best_k - 1];
    let mut mask: u8 = 0;
    let mut lo_sum: u32 = 0;
    let mut lo_cnt: u32 = 0;
    let mut hi_sum: u32 = 0;
    let mut hi_cnt: u32 = 0;

    for (i, &v) in p.iter().enumerate() {
        if v > thresh {
            mask |= 1 << i;
            hi_sum += v as u32;
            hi_cnt += 1;
        } else {
            lo_sum += v as u32;
            lo_cnt += 1;
        }
    }

    if hi_cnt == 0 || lo_cnt == 0 {
        let bg = GRAY256_LUT[((sum + 2) / 4) as usize];
        return Cell { ch: ' ', fg: 0, bg };
    }

    let mut bg = GRAY256_LUT[((lo_sum + lo_cnt / 2) / lo_cnt) as usize];
    let mut fg = GRAY256_LUT[((hi_sum + hi_cnt / 2) / hi_cnt) as usize];
    if fg == bg {
        return Cell { ch: ' ', fg: 0, bg };
    }

    // 对称翻转高半区掩码并交换前景色与背景色，把 16 种字形减半为 8 种
    if mask >= 8 {
        mask ^= 15;
        std::mem::swap(&mut fg, &mut bg);
    }
    if mask == 0 {
        return Cell { ch: ' ', fg: 0, bg };
    }

    Cell {
        ch: QUADRANT_CHARS[mask as usize],
        fg,
        bg,
    }
}

/// 将灰度帧转换为 1x2 半块网格（仅使用空格和上半块两个字符）
fn build_half_cells(raw: &[u8], cols: usize, rows: usize) -> Vec<Cell> {
    let mut cells = Vec::with_capacity(cols * rows);

    for r in 0..rows {
        let y0 = (r * 2) * cols;
        let y1 = (r * 2 + 1) * cols;
        for c in 0..cols {
            let fg = GRAY256_LUT[raw[y0 + c] as usize];
            let bg = GRAY256_LUT[raw[y1 + c] as usize];
            if fg == bg {
                cells.push(Cell { ch: ' ', fg: 0, bg });
            } else {
                cells.push(Cell { ch: '\u{2580}', fg, bg });
            }
        }
    }

    cells
}

/// 将灰度帧转换为 2x3 Unicode 六分块网格（按 26 级灰度聚类）
fn build_sextant_cells(raw: &[u8], cols: usize, rows: usize) -> Vec<Cell> {
    let pix_w = cols * 2;
    let mut cells = Vec::with_capacity(cols * rows);

    for r in 0..rows {
        let y0 = (r * 3) * pix_w;
        let y1 = (r * 3 + 1) * pix_w;
        let y2 = (r * 3 + 2) * pix_w;
        for c in 0..cols {
            let x = c * 2;
            let p = [
                raw[y0 + x],
                raw[y0 + x + 1],
                raw[y1 + x],
                raw[y1 + x + 1],
                raw[y2 + x],
                raw[y2 + x + 1],
            ];
            cells.push(cluster_sextant_cell(p));
        }
    }

    cells
}

/// 对六分块内 6 个灰度像素做全局最优 1D 二聚类，并对称归一以减半字形数
#[inline]
fn cluster_sextant_cell(p: [u8; 6]) -> Cell {
    let mut min_v = p[0];
    let mut max_v = p[0];
    let mut sum: u32 = p[0] as u32;
    for &v in &p[1..] {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
        sum += v as u32;
    }
    if max_v - min_v <= FLAT_CELL_TOLERANCE {
        let bg = GRAY256_LUT[((sum + 3) / 6) as usize];
        return Cell { ch: ' ', fg: 0, bg };
    }

    let mut sorted = p;
    sorted.sort_unstable();

    const INV_WEIGHTS: [u64; 5] = [72, 45, 40, 45, 72]; // 360 / [5, 8, 9, 8, 5]
    let total = sum as u64;
    let mut sum_lo: u64 = 0;
    let mut best_k: usize = 1;
    let mut best_score: u64 = 0;

    for k in 1..6 {
        sum_lo += sorted[k - 1] as u64;
        if sorted[k - 1] == sorted[k] {
            continue;
        }
        let sum_hi = total - sum_lo;
        let k64 = k as u64;
        let score = (sum_lo * sum_lo * (6 - k64) + sum_hi * sum_hi * k64) * INV_WEIGHTS[k - 1];
        if score > best_score {
            best_score = score;
            best_k = k;
        }
    }

    let thresh = sorted[best_k - 1];
    let mut mask: u8 = 0;
    let mut lo_sum: u32 = 0;
    let mut lo_cnt: u32 = 0;
    let mut hi_sum: u32 = 0;
    let mut hi_cnt: u32 = 0;

    for (i, &v) in p.iter().enumerate() {
        if v > thresh {
            mask |= 1 << i;
            hi_sum += v as u32;
            hi_cnt += 1;
        } else {
            lo_sum += v as u32;
            lo_cnt += 1;
        }
    }

    if hi_cnt == 0 || lo_cnt == 0 {
        let bg = GRAY256_LUT[((sum + 3) / 6) as usize];
        return Cell { ch: ' ', fg: 0, bg };
    }

    let mut bg = GRAY256_LUT[((lo_sum + lo_cnt / 2) / lo_cnt) as usize];
    let mut fg = GRAY256_LUT[((hi_sum + hi_cnt / 2) / hi_cnt) as usize];
    if fg == bg {
        return Cell { ch: ' ', fg: 0, bg };
    }

    // 对称翻转高半区掩码并交换前景色与背景色，将字形种类减半
    if mask >= 32 {
        mask ^= 63;
        std::mem::swap(&mut fg, &mut bg);
    }
    if mask == 0 {
        return Cell { ch: ' ', fg: 0, bg };
    }

    Cell {
        ch: sextant_char(mask),
        fg,
        bg,
    }
}

/// 将 6 位六分块掩码映射到对应的 Unicode 字符（严格遵循 Unicode 13 标准）
#[inline]
fn sextant_char(mask: u8) -> char {
    match mask {
        0 => ' ',
        21 => '\u{258C}', // 左半块
        42 => '\u{2590}', // 右半块
        63 => '\u{2588}', // 全块
        1..=20 => char::from_u32(0x1FB00 + (mask as u32) - 1).unwrap(),
        22..=41 => char::from_u32(0x1FB00 + (mask as u32) - 2).unwrap(),
        43..=62 => char::from_u32(0x1FB00 + (mask as u32) - 3).unwrap(),
        _ => ' ',
    }
}

/// 将灰度帧转换为经典黑底白字 ASCII 字符网格
fn build_ascii_cells(raw: &[u8], cols: usize, rows: usize) -> Vec<Cell> {
    let mut cells = Vec::with_capacity(cols * rows);
    for &px in raw {
        let ch = LUMA_LUT[px as usize] as char;
        let fg = if ch == ' ' { 0 } else { ANSI_WHITE };
        cells.push(Cell {
            ch,
            fg,
            bg: ANSI_BLACK,
        });
    }
    cells
}

/// 按绝对时钟逐帧输出，仅发送相对上一帧发生变化的单元格并用同步输出防撕裂
fn play_stream(rx: mpsc::Receiver<Vec<Cell>>, layout: CanvasLayout, frame_rate: f64) {
    let _terminal = TerminalGuard::enter();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    // 复用整帧输出缓冲与上一帧屏幕快照
    let mut out_buf: Vec<u8> = Vec::with_capacity(layout.rows * layout.cols * 2 + 64);
    let mut prev_frame: Option<Vec<Cell>> = None;
    let frame_period = Duration::from_secs_f64(1.0 / frame_rate);
    let mut start: Option<Instant> = None;
    let mut frame_idx: u64 = 0;

    while !STOP_REQUESTED.load(Ordering::Relaxed) {
        let frame = match rx.recv() {
            Ok(f) => f,
            Err(_) => break,
        };

        // 以首帧到达时刻作为基准时钟，排除启动解码耗时
        let origin = *start.get_or_insert_with(Instant::now);
        let target = origin + Duration::from_secs_f64(frame_idx as f64 / frame_rate);
        frame_idx += 1;

        // 对齐目标帧时刻：超前则休眠等待，明显落后则跳帧追赶节奏
        let now = Instant::now();
        if now < target {
            thread::sleep(target - now);
            if STOP_REQUESTED.load(Ordering::Relaxed) {
                break;
            }
        } else if now.duration_since(target) > frame_period {
            continue;
        }

        // 逐格比对差异，只对变化的局部片段移动光标、切换颜色并输出字符
        out_buf.clear();
        let mut changed = false;
        let mut cur_fg: Option<u8> = None;
        let mut cur_bg: Option<u8> = None;
        let mut cur_pos: Option<(usize, usize)> = None;

        for r in 0..layout.rows {
            let row_base = r * layout.cols;
            for c in 0..layout.cols {
                let idx = row_base + c;
                let cell = frame[idx];
                if let Some(prev) = prev_frame.as_deref() {
                    if prev[idx] == cell {
                        continue;
                    }
                }

                if !changed {
                    // 开启 DEC 2026 同步输出，让 Rex 原子刷新整帧避免撕裂
                    out_buf.extend_from_slice(b"\x1B[?2026h");
                    changed = true;
                }

                // 光标不连续时发绝对定位，连续相邻变化格则直接顺序写入
                if cur_pos != Some((r, c)) {
                    push_cursor_pos(&mut out_buf, layout.offset_row + r + 1, layout.offset_col + c + 1);
                }

                // 空格只需对齐背景色，块字符按需切换前景或背景色
                if cell.ch == ' ' {
                    if cur_bg != Some(cell.bg) {
                        push_sgr_256(&mut out_buf, None, Some(cell.bg));
                        cur_bg = Some(cell.bg);
                    }
                    out_buf.push(b' ');
                } else {
                    let need_fg = if cur_fg != Some(cell.fg) {
                        Some(cell.fg)
                    } else {
                        None
                    };
                    let need_bg = if cur_bg != Some(cell.bg) {
                        Some(cell.bg)
                    } else {
                        None
                    };
                    if need_fg.is_some() || need_bg.is_some() {
                        push_sgr_256(&mut out_buf, need_fg, need_bg);
                        if let Some(v) = need_fg {
                            cur_fg = Some(v);
                        }
                        if let Some(v) = need_bg {
                            cur_bg = Some(v);
                        }
                    }
                    let mut utf8 = [0u8; 4];
                    out_buf.extend_from_slice(cell.ch.encode_utf8(&mut utf8).as_bytes());
                }

                // 写入行末后清空追踪光标，避免受末列换行策略差异影响
                cur_pos = if c + 1 < layout.cols {
                    Some((r, c + 1))
                } else {
                    None
                };
            }
        }

        if changed {
            out_buf.extend_from_slice(b"\x1B[0m\x1B[?2026l");
            if out.write_all(&out_buf).is_err() || out.flush().is_err() {
                break;
            }
            prev_frame = Some(frame);
        }
    }
}

/// 写入 ANSI 256 色转义序列，仅发出发生变化的前景或背景通道
#[inline]
fn push_sgr_256(buf: &mut Vec<u8>, fg: Option<u8>, bg: Option<u8>) {
    buf.extend_from_slice(b"\x1B[");
    if let Some(c) = fg {
        buf.extend_from_slice(b"38;5;");
        push_u8(buf, c);
        if bg.is_some() {
            buf.push(b';');
        }
    }
    if let Some(c) = bg {
        buf.extend_from_slice(b"48;5;");
        push_u8(buf, c);
    }
    buf.push(b'm');
}

/// 写入绝对光标定位转义序列（1-based 行列号）
#[inline]
fn push_cursor_pos(buf: &mut Vec<u8>, row: usize, col: usize) {
    buf.extend_from_slice(b"\x1B[");
    push_usize(buf, row);
    buf.push(b';');
    push_usize(buf, col);
    buf.push(b'H');
}

/// 快速将 0..=255 转为十进制 ASCII 字节，避免走格式化引擎
#[inline]
fn push_u8(buf: &mut Vec<u8>, n: u8) {
    if n >= 100 {
        buf.push(b'0' + n / 100);
        buf.push(b'0' + (n / 10) % 10);
        buf.push(b'0' + n % 10);
    } else if n >= 10 {
        buf.push(b'0' + n / 10);
        buf.push(b'0' + n % 10);
    } else {
        buf.push(b'0' + n);
    }
}

/// 快速将无符号整数转为十进制 ASCII 字节
#[inline]
fn push_usize(buf: &mut Vec<u8>, mut n: usize) {
    if n == 0 {
        buf.push(b'0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut len = 0;
    while n > 0 {
        digits[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    for i in (0..len).rev() {
        buf.push(digits[i]);
    }
}

/// 构建 0..=255 灰度到 26 级标准 ANSI 灰阶色号的最近邻查找表
const fn build_gray256_lut() -> [u8; 256] {
    let mut lut = [ANSI_BLACK; 256];
    let mut v: usize = 0;
    while v < 256 {
        // 先比较纯黑 (0) 与纯白 (255)，再比较 232..=255 对应亮度 8 + 10*k
        let mut best_code = ANSI_BLACK;
        let mut best_dist = v;
        if 255 - v < best_dist {
            best_dist = 255 - v;
            best_code = ANSI_WHITE;
        }
        let mut k: usize = 0;
        while k < 24 {
            let level = 8 + 10 * k;
            let dist = if v >= level { v - level } else { level - v };
            if dist < best_dist {
                best_dist = dist;
                best_code = (232 + k) as u8;
            }
            k += 1;
        }
        lut[v] = best_code;
        v += 1;
    }
    lut
}

/// 构建 256 级灰度到 ASCII 密度字符的编译期查找表
const fn build_luma_lut() -> [u8; 256] {
    let mut lut = [b'@'; 256];
    let mut i = 0;
    while i < 256 {
        lut[i] = match i {
            0 => b' ',
            1..=21 => b'.',
            22..=43 => b',',
            44..=65 => b'-',
            66..=87 => b'~',
            88..=109 => b':',
            110..=131 => b';',
            132..=153 => b'=',
            154..=175 => b'!',
            176..=197 => b'*',
            198..=219 => b'#',
            220..=241 => b'$',
            _ => b'@',
        };
        i += 1;
    }
    lut
}
