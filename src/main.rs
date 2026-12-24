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

use clap::Parser;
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

/// 守护终端播放状态，在正常退出、中断或异常时恢复现场
struct TerminalGuard;

impl TerminalGuard {
    /// 切到备用屏并隐藏光标、关闭自动换行，适配 Rex 渲染并保护原屏历史
    fn enter() -> Self {
        {
            let mut out = io::stdout();
            // 启用备用屏、清屏回左上、隐藏光标、关闭自动换行
            let _ = write!(out, "\x1B[?1049h\x1B[2J\x1B[H\x1B[?25l\x1B[?7l");
            let _ = out.flush();
        }
        TERMINAL_DIRTY.store(true, Ordering::SeqCst);
        install_emergency_restore_hooks();
        TerminalGuard
    }

    /// 关闭同步输出并恢复光标、自动换行和主屏幕，多次调用安全
    fn restore() {
        if !TERMINAL_DIRTY.swap(false, Ordering::SeqCst) {
            return;
        }
        let mut out = io::stdout();
        // 先结束可能残留的同步输出，再恢复自动换行、光标并退回主屏
        let _ = write!(out, "\x1B[?2026l\x1B[?7h\x1B[?25h\x1B[?1049l");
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
#[command(version = "0.2.0", author = "Pascal Puffke <pascal@pascalpuffke.de>")]
struct Opts {
    /// 保留旧参数以兼容既有命令调用，管道模式不再落盘写缓存
    #[arg(short, long, help = "Deprecated: frames are streamed via ffmpeg pipe")]
    cache: Option<String>,
    /// 输入视频文件路径，供解码和探测帧率使用
    #[arg(
        short,
        long,
        help = "Input video file, can be any format as long as it's supported by ffmpeg."
    )]
    input: String,
    /// 播放列数，缺省取当前终端宽度
    #[arg(
        short,
        long,
        help = "Horizontal playback resolution [default: current terminal columns]"
    )]
    width: Option<u32>,
    /// 播放行数，缺省取当前终端高度
    #[arg(
        short,
        long,
        help = "Vertical playback resolution [default: current terminal rows]"
    )]
    height: Option<u32>,
    /// 目标播放帧率，缺省读取视频自身帧率
    #[arg(
        short,
        long,
        help = "Playback frame rate [default: input video FPS, or 30 should ffprobe fail]"
    )]
    fps: Option<f64>,
}

/// 解析参数、启动流式解码并按目标帧率播放
fn main() {
    let opts = Opts::parse();
    // 确定画布宽高，默认铺满当前终端窗口
    let term_dim = term_size::dimensions().unwrap_or((80, 24));
    let w = opts.width.unwrap_or(term_dim.0 as u32).max(1);
    let h = opts.height.unwrap_or(term_dim.1 as u32).max(1);
    // 确定目标帧率，未指定时探测视频原帧率并回落到 30
    let fps = opts
        .fps
        .filter(|v| *v > 0.0)
        .unwrap_or_else(|| get_frame_rate(&opts.input).unwrap_or(30.0));

    // 启动后台解码线程，将视频帧转为 ASCII 字节流送入有界通道
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(PREFETCH_FRAMES);
    let child = spawn_ffmpeg_decoder(&opts.input, w, h);
    let decoder = thread::spawn(move || decode_frames(child, (w * h) as usize, tx));

    // 主线程接管终端并按精确时钟渲染每一帧
    play_stream(rx, w as usize, h as usize, fps);

    // 通知解码线程结束并等待子进程回收，避免残留进程
    STOP_REQUESTED.store(true, Ordering::SeqCst);
    let _ = decoder.join();
}

/// 拉起 ffmpeg 子进程并将视频缩放为单通道灰度裸流输出到管道
fn spawn_ffmpeg_decoder(file_name: &str, width: u32, height: u32) -> Child {
    Command::new("ffmpeg")
        .args([
            "-loglevel",
            "error",
            "-i",
            file_name,
            "-an",
            "-vf",
            &format!("scale={}:{}:flags=area", width, height),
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

/// 从 ffmpeg 管道持续读取灰度帧，映射为 ASCII 字节后推入缓冲队列
fn decode_frames(mut child: Child, frame_size: usize, tx: mpsc::SyncSender<Vec<u8>>) {
    // 为管道输出套大缓冲，减少小块读系统调用
    let stdout = child.stdout.take().expect("ffmpeg stdout pipe missing");
    let mut reader = BufReader::with_capacity(frame_size.max(65536) * 4, stdout);

    loop {
        if STOP_REQUESTED.load(Ordering::Relaxed) {
            break;
        }
        // 完整读取一帧灰度像素，到达流末尾或读错即停止
        let mut frame = vec![0u8; frame_size];
        if reader.read_exact(&mut frame).is_err() {
            break;
        }
        // 用查找表原地把灰度值转成单字节 ASCII 字符
        for px in &mut frame {
            *px = LUMA_LUT[*px as usize];
        }
        // 发送到播放队列，接收端关闭说明播放已提前结束
        if tx.send(frame).is_err() {
            break;
        }
    }

    // 确保回收 ffmpeg 子进程，防止中途退出遗留后台进程
    let _ = child.kill();
    let _ = child.wait();
}

/// 探测输入视频的标称帧率，解析失败时返回空
fn get_frame_rate(video: &str) -> Option<f64> {
    let ffprobe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video,
        ])
        .output();

    if let Ok(out) = ffprobe {
        if let Ok(fps_str) = String::from_utf8(out.stdout) {
            if let Some((num, den)) = fps_str.trim().split_once('/') {
                if let (Ok(num), Ok(den)) = (num.parse::<f64>(), den.parse::<f64>()) {
                    if den > 0.0 && num > 0.0 {
                        return Some(num / den);
                    }
                }
            }
        }
    }

    None
}

/// 按绝对时钟逐帧输出到终端，用同步刷新和行级增量更新保证高帧率流畅度
fn play_stream(rx: mpsc::Receiver<Vec<u8>>, width: usize, height: usize, frame_rate: f64) {
    let _terminal = TerminalGuard::enter();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    // 复用整帧输出缓冲与上一帧快照，降低高频分配开销
    let mut out_buf: Vec<u8> = Vec::with_capacity(height * (width + 12) + 32);
    let mut prev_frame: Option<Vec<u8>> = None;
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

        // 仅输出相对上一帧有变化的行，静止帧直接跳过以节省传输带宽
        out_buf.clear();
        let mut changed = false;
        for row in 0..height {
            let offset = row * width;
            let line = &frame[offset..offset + width];
            let unchanged = prev_frame
                .as_deref()
                .map(|prev| &prev[offset..offset + width] == line)
                .unwrap_or(false);
            if unchanged {
                continue;
            }
            if !changed {
                // 开启 DEC 2026 同步输出，让 Rex 原子刷新整帧避免撕裂
                out_buf.extend_from_slice(b"\x1B[?2026h");
                changed = true;
            }
            // 用绝对行定位写入该行，不输出换行符以防末行触发滚屏
            let _ = write!(out_buf, "\x1B[{};1H", row + 1);
            out_buf.extend_from_slice(line);
        }

        if changed {
            out_buf.extend_from_slice(b"\x1B[?2026l");
            if out.write_all(&out_buf).is_err() || out.flush().is_err() {
                break;
            }
            prev_frame = Some(frame);
        }
    }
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
