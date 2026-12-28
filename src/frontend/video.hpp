#pragma once

#include "json.hpp"
#include "sf_server.hpp"
#include "../vision/preprocess.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fcntl.h>
#include <linux/memfd.h>
#include <poll.h>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

// Optional CPU-only media decoder. The caller resolves the attachment under
// the same policy as still images. FFmpeg receives only a seekable byte buffer.
namespace sf::video {
using Bytes = std::string_view;

inline bool is_webp(Bytes data) {
    return data.size() >= 12 && data.starts_with("RIFF") && data.substr(8,4) == "WEBP";
}

namespace detail {
struct Fd {
    int fd;
    explicit Fd(int f):fd(f){}
    Fd(const Fd&) = delete;
    ~Fd() { reset(); }
    void reset() { if (fd >= 0) ::close(fd); fd = -1; }
};

inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

inline const char* demuxer(Bytes data, bool still) {
    if (still && is_webp(data)) return "webp_pipe";
    if (!still && data.size() >= 12) {
        if (data.substr(4,4) == "ftyp") return "mov";
        if (data.starts_with("\x1a\x45\xdf\xa3")) return "matroska";
        if (data.starts_with("RIFF") && data.substr(8,4) == "AVI ") return "avi";
    }
    throw std::runtime_error("Expected MP4, MOV, WebM, Matroska or AVI bytes");
}

inline std::string extract(Bytes data, bool still, int max_frames, double fps) {
    const auto* format = demuxer(data, still);
    require(data.size() <= (64u << 20), "Media exceeds 64 MiB");
    static std::counting_semaphore<2> decoders(2);
    require(decoders.try_acquire_for(std::chrono::seconds(1)), "Media decoders busy");
    struct Release { ~Release(){ decoders.release(); } } release;
    Fd source(int(::syscall(SYS_memfd_create, "sf-video", MFD_CLOEXEC)));
    require(source.fd >= 0, "Cannot create media buffer");
    while (!data.empty()) {
        auto n = ::write(source.fd, data.data(), data.size());
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, "Cannot fill media buffer");
        data.remove_prefix(size_t(n));
    }
    require(::lseek(source.fd,0,SEEK_SET) == 0, "Cannot rewind media buffer");
    int p[2];
    require(::pipe2(p, O_CLOEXEC) == 0, "Cannot allocate media pipe");
    Fd reader(p[0]), writer(p[1]);
    std::string count = std::to_string(max_frames);
    // Select real frames, including the first frame of very short clips.
    std::string filter = still ? "null" :
        "setpts=PTS-STARTPTS,select='isnan(prev_selected_t)+gte(t-prev_selected_t,1/" +
        std::to_string(fps) + ")',scale=w='min(1024,iw)':h='min(1024,ih)':force_original_aspect_ratio=decrease";
    const char* args[] = {
        "ffmpeg","-nostdin","-hide_banner","-loglevel","error","-threads","1","-filter_threads","1",
        "-hwaccel","none","-max_alloc","134217728","-max_pixels","16777216","-protocol_whitelist","fd",
        "-codec_whitelist",still ? "webp" : "h264,hevc,mpeg4,mjpeg,vp8,vp9,av1,libdav1d",
        "-f",format,"-fd","0","-i","fd:","-map","0:v:0","-an","-sn","-dn","-vf",filter.c_str(),
        "-fps_mode","passthrough","-frames:v",count.c_str(),"-threads","1","-pix_fmt","rgb24",
        "-f","image2pipe","-c:v","ppm","pipe:1",nullptr};
    const char* env[] = {"OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", nullptr};
    // No inherited API credentials, listeners, GPU descriptors or paths.
    // Build all strings in the parent and use only syscalls before exec.
    const pid_t child = ::fork();
    require(child >= 0, "Cannot start media decoder");
    if (!child) {
        const rlimit mem{2ULL<<30,2ULL<<30}, cpu{7,7}, none{0,0};
        if (::dup2(source.fd,0) < 0 || ::dup2(writer.fd,1) < 0 ||
            ::fcntl(0,F_SETFD,0) < 0 || ::fcntl(1,F_SETFD,0) < 0 ||
            ::syscall(SYS_close_range, 2u, ~0u, 0u) ||
            ::setrlimit(RLIMIT_AS,&mem) || ::setrlimit(RLIMIT_CPU,&cpu) ||
            ::setrlimit(RLIMIT_CORE,&none) || ::setrlimit(RLIMIT_FSIZE,&none)) ::_exit(126);
        ::execve("/usr/bin/ffmpeg",const_cast<char* const*>(args),const_cast<char* const*>(env));
        ::_exit(127);
    }
    writer.reset();
    source.reset();
    struct Reaper {
        pid_t pid;
        ~Reaper() {
            if (pid <= 0) return;
            ::kill(pid, SIGKILL);
            while (::waitpid(pid,nullptr,0) < 0 && errno == EINTR) {}
        }
    } reaper{child};
    const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(10);
    std::string bytes;
    std::array<char,32768> buf;
    bool eof = false;
    int status = 0;
    for (;;) {
        require(std::chrono::steady_clock::now() < until, "Media decode timed out");
        if (eof) {
            auto w = ::waitpid(child,&status,WNOHANG);
            if (w == child) { reaper.pid = -1; break; }
            if (w < 0 && errno == EINTR) continue;
            if (w < 0) { reaper.pid = -1; throw std::runtime_error("Media child unavailable"); }
            ::poll(nullptr,0,2);
            continue;
        }
        pollfd f{reader.fd,POLLIN,0};
        const auto rc = ::poll(&f,1,100);
        if (!rc || (rc < 0 && errno == EINTR)) continue;
        require(rc > 0, "Cannot poll media decoder");
        auto n = ::read(reader.fd,buf.data(),buf.size());
        if (n < 0 && errno == EINTR) continue;
        require(n >= 0, "Cannot read media decoder");
        if (!n) { eof = true; continue; }
        require(bytes.size()+size_t(n) <= (52u<<20),"Decoded media exceeds output limit");
        bytes.append(buf.data(),size_t(n));
    }
    if (WIFEXITED(status) && WEXITSTATUS(status)==127)
        throw std::runtime_error("Video and WebP require ffmpeg");
    require(WIFEXITED(status) && !WEXITSTATUS(status) && !bytes.empty(),
            "Invalid media or unsupported ffmpeg decoder");
    return bytes;
}

inline vision::Image read_ppm(Bytes& data) {
    auto number = [&](char separator) {
        int n = 0;
        const char* end = data.data()+data.size();
        const auto [last,code] = std::from_chars(data.data(),end,n);
        require(code==std::errc{} && last<end && *last==separator && n>0, "Invalid media dimensions");
        data.remove_prefix(size_t(last-data.data())+1);
        return n;
    };
    require(data.starts_with("P6\n"),"Invalid media frame");
    data.remove_prefix(3);
    vision::Image img;
    img.w = number(' ');
    img.h = number('\n');
    require(number('\n')==255 && uint64_t(img.w)*img.h <= (16u<<20), "Invalid RGB frame");
    const size_t size = size_t(img.w)*img.h*3;
    require(size <= data.size(), "Truncated RGB frame");
    img.rgb.assign(data.begin(),data.begin()+size);
    data.remove_prefix(size);
    return img;
}
} // namespace detail

inline vision::Image webp(Bytes bytes) {
    const auto raw = detail::extract(bytes,true,1,1);
    Bytes view = raw;
    return detail::read_ppm(view);
}

template<class Decode>
std::string expand(const json::Value& p, const ServerConfig& cfg,
                   std::vector<VisionFrame>& media, Decode decode) {
    using detail::require;
    require(cfg.vision_dynamic, "Video requires --vision dynamic");
    require(media.size()<16,"At most 16 vision frames per request");
    const auto& src = p.contains("source") ? p.get("source") :
                      p.contains("video_url") ? p.get("video_url") :
                      p.contains("input_video") ? p.get("input_video") : p.get("video");
    const auto& rate = p.contains("fps") ? p.get("fps") : src.get("fps");
    const auto& maxn = p.contains("max_frames") ? p.get("max_frames") : src.get("max_frames");
    const double fps = rate.as_double(2.0);
    if (p.contains("fps") || src.contains("fps"))
        require(rate.is_number() && std::isfinite(fps) && fps>=0.001 && fps<=60, "Invalid video fps");
    const auto requested = maxn.as_int(16);
    if (p.contains("max_frames") || src.contains("max_frames"))
        require(maxn.is_int() && requested>=4 && requested<=768, "Invalid video max_frames");
    const int budget = cfg.video_max_tokens ? cfg.video_max_tokens : 12288;
    require(budget>=1 && budget<=16384,"Invalid video token budget");
    const int frames = std::min({int(requested), 16-int(media.size()), std::max(1,budget/64)});
    std::string mime = src.get("media_type").as_string();
    const bool encoded = src.contains("data");
    const auto& value = encoded ? src.get("data") : src.is_object() ? src.get("url") : src;
    require(value.is_string() && !value.as_string().empty(), "Missing video data or URL");
    const auto data = decode(value.as_string(),mime,cfg,!encoded);
    const auto raw = detail::extract(data,false,frames,fps);
    Bytes view = raw;
    std::vector<vision::Image> decoded;
    while (!view.empty()) {
        require(int(decoded.size()) < frames, "Too many decoded frames");
        decoded.push_back(detail::read_ppm(view));
    }
    vision::Geometry geometry{};
    geometry.max_tokens = std::min(geometry.max_tokens,budget/int(decoded.size()));
    geometry.min_tokens = std::min(geometry.min_tokens,geometry.max_tokens);
    size_t pixels = 0;
    for (const auto& f : media) pixels += size_t(f.w) * f.h;
    std::string markers;
    for (const auto& input : decoded) {
        const auto size = vision::fit_size(input.w,input.h,geometry);
        pixels += size_t(size.w)*size.h;
        require(size.w>0 && size.h>0 && pixels<=(16u<<20), "Video patch budget exceeded");
        std::vector<float> planar;
        vision::normalize_planar(vision::to_canvas(input,size),planar);
        auto& frame = media.emplace_back();
        frame.w = size.w;
        frame.h = size.h;
        vision::patchify(planar,size,geometry,frame.patches);
        markers += "[SF_VISION_5]";
    }
    return markers;
}
} // namespace sf::video
