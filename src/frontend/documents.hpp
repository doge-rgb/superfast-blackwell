#pragma once
#include "document_text.hpp"
#include "digest.hpp"
#include "json.hpp"
#include "sf_server.hpp"
#include "../vision/preprocess.hpp"
#include "video.hpp"
#include <deque>
#include <mutex>
#include <semaphore>
#include <chrono>
#include <netdb.h>
#include <poll.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <linux/openat2.h>
#include <unistd.h>

namespace sf {
inline thread_local std::vector<VisionFrame> media;
namespace doc {
using json::Value;
inline Text unbase64(View src) {
    static const auto lookup=[] {
        std::array<int,256> table;
        table.fill(-1);
        int i=0;
        for (auto c:View("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"))
            table[uint8_t(c)]=i++;
        return table;
    }();
    unsigned acc=0,bits=0,pad=0;
    Text out;
    for (unsigned char c:src) {
        if (c=='\r' || c=='\n' || c==' ' || c=='\t') continue;
        if (c=='=') {++pad;continue;}
        check(!pad && lookup[c]>=0,"Invalid document or image base64");
        acc=(acc<<6)|unsigned(lookup[c]);
        bits+=6;
        if (bits>=8) {
            bits-=8;
            check(out.size()<limit,"Decoded attachment too large");
            out+=char(acc>>bits);
        }
    }
    check(!out.empty() && pad<=2 && (pad==0 || bits==pad*2) && bits<6 && !(acc&((1u<<bits)-1)),
          "Truncated document or image base64");
    return out;
}
struct Fd {
    int fd;
    explicit Fd(int f):fd(f){}
    Fd(const Fd&)=delete;
    ~Fd(){if(fd>=0) ::close(fd);}
};
inline Text local_file(View path,const ServerConfig& cfg) {
    check(!cfg.image_remote_only && path.starts_with('/') && path.find('\0')==View::npos,"Local attachment denied");
    for (auto dir:cfg.image_dirs) {
        if (dir.empty()) continue;
        if (dir.back()!='/') dir+='/';
        if (!path.starts_with(dir)) continue;
        Fd root(open(dir.c_str(),O_DIRECTORY|O_CLOEXEC|O_PATH));
        check(root.fd>=0,"Attachment directory unavailable");
        struct open_how how{};
        how.flags=O_RDONLY|O_CLOEXEC|O_NONBLOCK;
        how.resolve=RESOLVE_BENEATH|RESOLVE_NO_SYMLINKS|RESOLVE_NO_MAGICLINKS;
        Fd in(syscall(SYS_openat2,root.fd,Text(path.substr(dir.size())).c_str(),&how,sizeof(how)));
        struct stat st{};
        check(in.fd>=0 && !fstat(in.fd,&st) && S_ISREG(st.st_mode) && st.st_size>0 && size_t(st.st_size)<=limit,
              "Attachment unavailable or exceeds size limit");
        Text out(st.st_size,'\0');
        size_t done=0;
        while (done<out.size()) {
            auto n=read(in.fd,out.data()+done,out.size()-done);
            check(n>0,"Short attachment read");
            done+=n;
        }
        return out;
    }
    throw std::runtime_error("Local attachment outside --image-dir");
}
inline Text fetch(View url,const ServerConfig& cfg) {
    if (url.starts_with("file://")) return local_file(url.substr(7),cfg);
    if (url.starts_with('/')) return local_file(url,cfg);
    check(url.starts_with("http://") && url.size()<=8192,"Use data: or an explicitly allowed HTTP source");
    for (unsigned char c:url) check(c>32 && c<127 && c!='#' && c!='\\',"Invalid attachment URL");
    url.remove_prefix(7);
    size_t slash=url.find('/');
    auto authority=url.substr(0,slash);
    check(!authority.empty() && authority.find('@')==View::npos &&
          std::find(cfg.image_url_hosts.begin(),cfg.image_url_hosts.end(),authority)!=cfg.image_url_hosts.end(),
          "Attachment host not allowed by --image-url-host");
    auto colon=authority.rfind(':');
    if (authority.ends_with(']')) colon=View::npos;
    auto host=authority.substr(0,colon);
    if (host.starts_with('[') && host.ends_with(']')) host=host.substr(1,host.size()-2);
    auto port=colon==View::npos?80:num(authority.substr(colon+1));
    check(port>0 && port<=65535 && !host.empty());
    addrinfo hints{},*addresses=nullptr;
    hints.ai_socktype=SOCK_STREAM;
    hints.ai_flags=AI_NUMERICSERV;
    check(getaddrinfo(Text(host).c_str(),std::to_string(port).c_str(),&hints,&addresses)==0,"Attachment host unavailable");
    std::unique_ptr<addrinfo,decltype(&freeaddrinfo)> cleanup(addresses,freeaddrinfo);
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
    for (auto* a=addresses;a;a=a->ai_next) {
        Fd sock(socket(a->ai_family,SOCK_STREAM|SOCK_CLOEXEC|SOCK_NONBLOCK,0));
        if (sock.fd<0) continue;
        if (connect(sock.fd,a->ai_addr,a->ai_addrlen) && errno!=EINPROGRESS) continue;
        auto ready=[&](short events) {
            auto left=std::chrono::duration_cast<std::chrono::milliseconds>(deadline-std::chrono::steady_clock::now());
            pollfd p{sock.fd,events,0};
            check(left.count()>0 && poll(&p,1,int(left.count()))>0,"Attachment fetch timed out");
        };
        Text request="GET "+(slash==View::npos?"/":Text(url.substr(slash)))+
                     " HTTP/1.0\r\nHost: "+Text(authority)+"\r\nConnection: close\r\n\r\n";
        ready(POLLOUT);
        if (send(sock.fd,request.data(),request.size(),MSG_NOSIGNAL)!=ssize_t(request.size())) continue;
        Text response;
        while (true) {
            char buf[32768];
            ready(POLLIN);
            auto n=recv(sock.fd,buf,sizeof(buf),0);
            if (!n) break;
            check(n>0,"Attachment read error");
            append(response,View(buf,n));
        }
        auto split=response.find("\r\n\r\n");
        check(split<=32768 && (response.starts_with("HTTP/1.0 200 ") || response.starts_with("HTTP/1.1 200 ")),
              "Attachment fetch failed or redirected");
        auto header=response.substr(0,split);
        for (char& c:header) c=char(std::tolower(uint8_t(c)));
        check(header.find("transfer-encoding:")==Text::npos,"Unsupported attachment transfer encoding");
        return response.substr(split+4);
    }
    throw std::runtime_error("Cannot connect to attachment host");
}
inline Text decode(View data,Text& mime,const ServerConfig& cfg,bool url) {
    if (data.starts_with("data:")) {
        auto split=data.find(',');
        check(split>=12 && split<1024 && data.substr(0,split).ends_with(";base64"),"Expected base64 data URL");
        mime=data.substr(5,split-12);
        data.remove_prefix(split+1);
    } else if (url) return fetch(data,cfg);
    return unbase64(data);
}

inline Text cached(View bytes,View name,View mime) {
    struct Entry {std::array<unsigned char,32> key; Text text;};
    static std::mutex mu;
    static std::deque<Entry> items;
    static size_t total=0;
    static std::counting_semaphore<2> slots(2);
    // Include parsing mode, so bytes cached as plain text cannot stand in for
    // a malformed archive/PDF. Names themselves are framed per request.
    auto hash=sha256(bytes);
    Text input(reinterpret_cast<const char*>(hash.data()),hash.size());
    input+=mime;
    input+='\0';
    input+=name.substr(name.rfind('.')==View::npos?name.size():name.rfind('.'));
    auto key=sha256(input);
    {
        std::lock_guard lock(mu);
        for (const auto& entry:items) if (entry.key==key) return entry.text;
    }
    slots.acquire();
    struct Release { ~Release(){ slots.release(); } } release;
    auto body=document_text(bytes,name,mime);
    std::lock_guard lock(mu);
    while (!items.empty() && (items.size()>=32 || total+body.size()>limit)) {
        total-=items.front().text.size();
        items.pop_front();
    }
    items.push_back({key,body});
    total+=body.size();
    return body;
}
inline Text attachment(const Value& part,const ServerConfig& cfg) {
    const auto& source=part.get("source");
    auto& f=part.get("file").is_object()?part.get("file"):part;
    Text name=f.get("filename").as_string_or(part.get("title").as_string_or("document"));
    check(name.size()<4096,"Attachment filename too long");
    for (char& c:name) if (uint8_t(c)<32 || c=='"' || c=='<' || c=='>') c='_';
    Text mime=source.get("media_type").as_string_or(f.get("mime_type").as_string());
    Text data;
    if (source.get("type").as_string()=="text") data=source.get("data").as_string();
    else if (source.get("type").as_string()=="content") {
        const auto& content=source.get("content");
        if (content.is_string()) data=content.as_string();
        else for (const auto& item:content.as_array()) {
            check(item.get("type").as_string()=="text","Expected document text");
            append(data,item.get("text").as_string());
        }
    } else if (source.contains("data")) data=decode(source.get("data").as_string(),mime,cfg,false);
    else if (source.contains("url")) data=decode(source.get("url").as_string(),mime,cfg,true);
    else if (f.contains("file_data")) data=decode(f.get("file_data").as_string(),mime,cfg,false);
    else if (f.contains("file_url")) {
        auto& url=f.get("file_url");
        data=decode(url.is_object()?url.get("url").as_string():url.as_string(),mime,cfg,true);
    } else check(false,"Send file_data or a file_url, not a stored file ID");
    Text text="<document name=\""+name+"\">\n";
    if (part.get("context").is_string()) append(text,"<context>"+part.get("context").as_string()+"</context>\n");
    append(text,cached(data,name,mime));
    append(text,"\n</document>");
    return text;
}
inline void image(const Value& p,const ServerConfig& cfg) {
    check(cfg.vision_dynamic,"Images require --vision dynamic");
    check(media.size()<16,"Too many images");
    const auto& src=p.get("source");
    Text mime=src.get("media_type").as_string();
    const auto& value=src.contains("data")?src.get("data"):
                      src.contains("url")?src.get("url"):p.get("image_url");
    Text data=decode(value.is_object()?value.get("url").as_string():value.as_string(),mime,cfg,!src.contains("data"));
    vision::Image input;
    Text err;
    if (video::is_webp(data)) input=video::webp(data);
    else if (!vision::decode_image(reinterpret_cast<const uint8_t*>(data.data()),data.size(),input,err))
        throw std::runtime_error("Invalid image: "+err);
    vision::Geometry geometry{};
    auto size=vision::fit_size(input.w,input.h,geometry);
    size_t pixels=size_t(size.w)*size.h;
    for (const auto& frame:media) pixels+=size_t(frame.w)*frame.h;
    check(size.w>0 && size.h>0 && pixels<=(16u<<20),"Image patch budget exceeded");
    std::vector<float> planar;
    vision::normalize_planar(vision::to_canvas(input,size),planar);
    auto& frame=media.emplace_back();
    frame.w=size.w;
    frame.h=size.h;
    frame.start=-1;
    vision::patchify(planar,size,geometry,frame.patches);
}
inline void normalize(Value& v,const ServerConfig& cfg,bool& changed,size_t& room,size_t& count,unsigned depth=0) {
    check(depth<=32,"Attachment nesting limit");
    if (v.is_array()) {
        for (auto& item:v.as_array_mut()) normalize(item,cfg,changed,room,count,depth+1);
        return;
    }
    if (!v.is_object()) return;
    const auto& type=v.get("type").as_string();
    Text text;
    if (type=="file" || type=="input_file" || type=="document") {
        check(++count<=128,"Too many attachments");
        text=attachment(v,cfg);
    } else if (type=="image" || type=="image_url" || type=="input_image") {
        image(v,cfg);
        text="[SF_VISION_5]";
    } else if (type=="video" || type=="video_url" || type=="input_video") {
        text=video::expand(v,cfg,media,decode);
    } else {
        for (const char* key:{"content","messages","input"})
            if (Value* child=v.find_mut(key);child && (child->is_array() || (child->is_object() && View(key)!="input")))
                normalize(*child,cfg,changed,room,count,depth+1);
        return;
    }
    check(text.size()<=room,"Expanded attachments exceed document limit");
    room-=text.size();
    changed=true;
    v=Value::object();
    v.set("type","text");
    v.set("text",std::move(text));
}
} // namespace doc

inline bool normalize_documents(std::string& body,const ServerConfig& cfg,std::string& error) {
    media.clear();
    // No parse or copy for single-string prompts without typed content.
    if (body.find("\"type\"")==body.npos && body.find("\\u")==body.npos) return true;
    try {
        json::Value req;
        if (!json::parse(body,req,&error)) return false;
        bool changed=false;
        size_t room=doc::limit,count=0;
        for (auto key:{"input","messages"}) if (auto* items=req.find_mut(key))
            doc::normalize(*items,cfg,changed,room,count);
        if (changed) body=req.dump();
        return true;
    } catch (const std::exception& e) {
        media.clear();
        error=e.what();
        return false;
    }
}
} // namespace sf
