#pragma once

// Inline office and PDF text extraction. No subprocesses, disk extraction,
// embedded code, external relationships, or XML entity expansion.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cctype>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <zlib.h>

namespace sf::doc {
using View=std::string_view;
using Text=std::string;
constexpr size_t limit=64u<<20;
inline void check(bool ok,const char* message="Malformed document") {
    if (!ok) throw std::runtime_error(message);
}
inline void append(Text& out,View v) {
    check(v.size()<=limit && out.size()<=limit-v.size(),"Expanded document exceeds 64 MiB");
    out.append(v);
}
inline void utf8(Text& out,unsigned n) {
    check(n<=0x10ffff && (n<0xd800 || n>0xdfff),"Invalid Unicode character");
    if (n<=127) out+=char(n);
    else {
        if (n>65535) out+=char(0xf0|(n>>18));
        if (n>2047) out+=char((n>65535?0x80:0xe0)|((n>>12)&63));
        out+=char((n>2047?0x80:0xc0)|((n>>6)&63));
        out+=char(0x80|(n&63));
    }
}
inline unsigned num(View s,int base=10) {
    unsigned n=0;
    auto r=std::from_chars(s.data(),s.data()+s.size(),n,base);
    check(r.ec==std::errc{} && r.ptr==s.data()+s.size(),"Invalid document index");
    return n;
}
inline Text inflate_bytes(View in,bool raw,size_t budget) {
    z_stream z{};
    check(in.size()<=limit && inflateInit2(&z,raw?-15:15)==Z_OK,"Cannot start inflater");
    struct Cleanup { z_stream* z; ~Cleanup(){inflateEnd(z);} } cleanup{&z};
    z.next_in=reinterpret_cast<Bytef*>(const_cast<char*>(in.data()));
    z.avail_in=uInt(in.size());
    Text out;
    std::array<Bytef,32768> buf;
    while (true) {
        z.next_out=buf.data();
        z.avail_out=buf.size();
        int rc=inflate(&z,Z_NO_FLUSH);
        size_t bytes=buf.size()-z.avail_out;
        check(bytes<=budget,"Deflate stream exceeds document limit");
        budget-=bytes;
        out.append(reinterpret_cast<const char*>(buf.data()),bytes);
        if (rc==Z_STREAM_END) break;
        check(rc==Z_OK && bytes,"Malformed compressed stream");
    }
    return out;
}
struct Zip {
    View src;
    std::map<Text,size_t,std::less<>> entries;
    unsigned parts=0;
    size_t budget=limit;
    unsigned u(size_t off,size_t n=2) const {
        check(off<=src.size() && n<=src.size()-off,"Truncated ZIP");
        unsigned v=0;
        for (size_t i=0;i<n;i++) v|=unsigned(uint8_t(src[off+i]))<<(8*i);
        return v;
    }
    explicit Zip(View data):src(data) {
        size_t end=src.rfind("PK\005\006");
        check(end!=View::npos && end+22<=src.size() && end+22+u(end+20)==src.size(),"Missing ZIP directory");
        unsigned count=u(end+10);
        check(count<=10000 && u(end+4,4)==0 && count==u(end+8),"Unsupported ZIP directory");
        size_t p=u(end+16,4);
        check(p+u(end+12,4)==end);
        for (unsigned i=0;i<count;i++) {
            check(p+46<=end && u(p,4)==0x02014b50);
            size_t len=u(p+28),extra=u(p+30),comment=u(p+32);
            check(len<=4096 && p+46+len+extra+comment<=end);
            check(entries.emplace(Text(src.substr(p+46,len)),p).second,"Duplicate ZIP entry");
            p+=46+len+extra+comment;
        }
        check(p==end);
    }
    Text part(View name) {
        auto it=entries.find(name);
        check(++parts<=1000 && it!=entries.end(),"Missing or excessive Office parts");
        size_t p=it->second,h=u(p+42,4);
        unsigned method=u(p+10),bytes=u(p+20,4),size=u(p+24,4);
        check(!(u(p+8)&1) && (method==0 || method==8) && u(h,4)==0x04034b50 && u(h+8)==method,
              "Unsupported Office compression");
        size_t start=h+30+u(h+26)+u(h+28);
        check(start+bytes<=src.size() && size<=budget && name==src.substr(h+30,u(h+26)),
              "Office part exceeds document limit");
        auto data=src.substr(start,bytes);
        check(method!=0 || size==bytes);
        Text s=method?inflate_bytes(data,true,size):Text(data);
        check(s.size()==size && crc32(0,reinterpret_cast<const Bytef*>(s.data()),size)==u(p+16,4),
              "Office part failed checksum");
        budget-=size;
        return s;
    }
};
inline Text entities(View in) {
    Text s;
    while (!in.empty()) {
        auto p=in.find('&');
        s+=in.substr(0,p);
        if (p==View::npos) break;
        in.remove_prefix(p+1);
        auto q=in.find(';');
        check(q<16,"Invalid XML entity");
        auto name=in.substr(0,q);
        if (name=="amp") s+='&';
        else if (name=="lt") s+='<';
        else if (name=="gt") s+='>';
        else if (name=="quot") s+='"';
        else if (name=="apos") s+='\'';
        else if (name.starts_with("#x")) utf8(s,num(name.substr(2),16));
        else if (name.starts_with("#")) utf8(s,num(name.substr(1)));
        else check(false,"Unknown XML entity");
        in.remove_prefix(q+1);
    }
    return s;
}
inline Text attr(View tag,View key) {
    size_t pos=0;
    while ((pos=tag.find(key,pos))!=View::npos) {
        size_t val=pos+key.size();
        if (pos && std::isspace(uint8_t(tag[pos-1])) && val+1<tag.size() && tag[val]=='=' &&
            (tag[val+1]=='"' || tag[val+1]=='\'')) {
            auto end=tag.find(tag[val+1],val+2);
            check(end!=View::npos);
            return entities(tag.substr(val+2,end-val-2));
        }
        pos=val;
    }
    return {};
}
template<class F> void xml(View s,F f) {
    std::vector<View> stack;
    while (!s.empty()) {
        auto a=s.find('<');
        if (a==View::npos) break;
        if (a && !stack.empty()) {
            auto name=stack.back();
            if (name=="t" || name=="v") f(name,false,View{},s.substr(0,a));
        }
        s.remove_prefix(a+1);
        if (s.starts_with("!--")) {
            auto p=s.find("-->");
            check(p!=View::npos);
            s.remove_prefix(p+3);
            continue;
        }
        size_t b=s.find('>');
        check(b>0 && b<=65536,"Invalid Office XML");
        auto tag=s.substr(0,b);
        s.remove_prefix(b+1);
        if (tag.front()=='?') continue;
        check(tag.front()!='!',"Office XML declarations are not supported");
        bool end=tag.front()=='/',single=tag.back()=='/';
        if (end) tag.remove_prefix(1);
        View name=tag.substr(0,tag.find_first_of(" \r\n\t/"));
        if (name.find(':')!=View::npos) name.remove_prefix(name.rfind(':')+1);
        check(!name.empty());
        if (!end) {
            check(stack.size()<256,"Office XML nesting limit");
            stack.push_back(name);
            f(name,false,tag,View{});
        }
        if (end || single) {
            check(!stack.empty() && stack.back()==name,"Mismatched Office XML tag");
            stack.pop_back();
            f(name,true,tag,View{});
        }
    }
    check(stack.empty(),"Truncated Office XML");
}
inline Text office(View bytes) {
    Zip z(bytes);
    Text out;
    auto paragraphs=[&](View path) {
        bool row=false,first=false;
        xml(z.part(path),[&](View tag,bool close,View,View value){
            if (tag=="tr") {row=!close; first=true; if (close) append(out,"\n");}
            if (tag=="tc" && !close) {if (!first) append(out," | "); first=false;}
            if (tag=="t" && !value.empty()) append(out,entities(value));
            if (tag=="p" && close && !row) append(out,"\n");
            if (!close && tag=="tab") append(out,"\t");
            if (!close && (tag=="br" || tag=="cr")) append(out,"\n");
        });
    };
    if (z.entries.contains("word/document.xml")) {
        paragraphs("word/document.xml");
        return out;
    }
    bool slides=z.entries.contains("ppt/presentation.xml");
    Text base=slides?"ppt/":"xl/",main=slides?"presentation.xml":"workbook.xml";
    auto rels=base+"_rels/"+main+".rels";
    std::map<Text,Text> targets;
    if (z.entries.contains(rels))
        xml(z.part(rels),[&](View name,bool close,View tag,View){
            if (name=="Relationship" && !close && attr(tag,"TargetMode")!="External") {
                Text dest=attr(tag,"Target");
                if (dest.empty()) return;
                if (dest.front()=='/') dest.erase(0,1);
                else dest=base+dest;
                check(targets.size()<10000);
                targets[attr(tag,"Id")]=dest;
            }
        });
    std::vector<Text> shared;
    Text item;
    if (!slides && z.entries.contains("xl/sharedStrings.xml"))
        xml(z.part("xl/sharedStrings.xml"),[&](View name,bool close,View,View text){
            if (name=="t" && !text.empty()) append(item,entities(text));
            if (name=="si" && close) {
                check(shared.size()<1000000);
                shared.push_back(std::move(item));
                item.clear();
            }
        });
    unsigned pages=0;
    xml(z.part(base+main),[&](View name,bool close,View tag,View){
        if (close || name!=(slides?"sldId":"sheet")) return;
        check(++pages<=1000);
        auto it=targets.find(attr(tag,"r:id"));
        Text part=it!=targets.end()?it->second:
            base+(slides?"slides/slide":"worksheets/sheet")+std::to_string(pages)+".xml";
        if (pages>1) append(out,"\n");
        if (slides) {
            append(out,"[slide "+std::to_string(pages)+"]\n");
            paragraphs(part);
        } else {
            append(out,"[sheet "+attr(tag,"name")+"]\n");
            Text kind,value;
            bool first=true;
            xml(z.part(part),[&](View key,bool end,View cell,View data) {
                if (key=="row") {
                    first=true;
                    if (end) append(out,"\n");
                }
                if (key=="c" && !end) {kind=attr(cell,"t");value.clear();}
                if ((key=="v" || key=="t") && !data.empty()) append(value,entities(data));
                if (key=="c" && end) {
                    if (!first) append(out," | ");
                    first=false;
                    if (kind=="s" && !value.empty()) {
                        size_t i=num(value);
                        check(i<shared.size(),"Bad shared cell index");
                        append(out,shared[i]);
                    } else if (kind=="b") append(out,value=="1"?"TRUE":"FALSE");
                    else append(out,value);
                }
            });
        }
    });
    return out;
}

inline Text utf16be(View bytes) {
    check(bytes.size()%2==0,"Malformed UTF-16 in PDF");
    auto word=[&](size_t p) { return (unsigned(uint8_t(bytes[p]))<<8)|uint8_t(bytes[p+1]); };
    Text s;
    for (size_t i=0;i<bytes.size();i+=2) {
        unsigned c=word(i);
        if (i==0 && c==0xfeff) continue;
        if (c>=0xd800 && c<=0xdbff) {
            i+=2;
            check(i<bytes.size() && word(i)>=0xdc00 && word(i)<=0xdfff);
            c=0x10000+((c-0xd800)<<10)+(word(i)-0xdc00);
        }
        utf8(s,c);
    }
    return s;
}
struct PdfTokens {
    View data;
    size_t pos=0;
    char peek() const { return pos<data.size()?data[pos]:0; }
    static bool blank(char c) { return c==0 || std::isspace(uint8_t(c)); }
    static bool delim(char c) { return blank(c) || View("()<>[]{}/%").find(c)!=View::npos; }
    void skip() {
        while (pos<data.size()) {
            if (peek()=='%') {
                auto e=data.find_first_of("\r\n",pos);
                pos=e==View::npos?data.size():e;
            } else if (blank(peek())) ++pos;
            else break;
        }
    }
    View next() {
        skip();
        if (pos>=data.size()) return {};
        size_t begin=pos;
        auto c=data[pos++];
        if (c=='(') {
            int depth=1;
            while (depth && pos<data.size()) {
                auto d=data[pos++];
                if (d=='\\' && pos<data.size()) ++pos;
                else if (d=='(') depth++;
                else if (d==')') depth--;
            }
            check(!depth,"Unterminated PDF literal");
        } else if ((c=='<' || c=='>') && peek()==c) ++pos;
        else if (c=='<') {
            auto end=data.find('>',pos);
            check(end!=View::npos,"Unclosed PDF hex string");
            pos=end+1;
        } else if (c=='/' || !delim(c)) while (pos<data.size() && !delim(peek())) ++pos;
        return data.substr(begin,pos-begin);
    }
    static Text bytes(View token) {
        check(token.size()>=2);
        Text out;
        if (token.front()=='<') {
            int upper=-1;
            for (size_t i=1;i+1<token.size();i++) {
                if (blank(token[i])) continue;
                int n=int(num(token.substr(i,1),16));
                if (upper<0) upper=n;
                else {out+=char(upper*16+n);upper=-1;}
            }
            if (upper>=0) out+=char(upper*16);
            return out;
        }
        check(token.front()=='(');
        token.remove_suffix(1);
        for (size_t i=1;i<token.size();i++) {
            char c=token[i];
            if (c=='\\' && i+1<token.size()) {
                c=token[++i];
                if (c>='0' && c<='7') {
                    unsigned v=c-'0';
                    for (int k=0;k<2 && i+1<token.size() && token[i+1]>='0' && token[i+1]<='7';k++)
                        v=v*8+token[++i]-'0';
                    c=char(v);
                } else if (c=='n') c='\n';
                else if (c=='r') c='\r';
                else if (c=='t') c='\t';
                else if (c=='b') c='\b';
                else if (c=='f') c='\f';
                else if (c=='\n' || c=='\r') {
                    if (c=='\r' && i+1<token.size() && token[i+1]=='\n') ++i;
                    continue;
                }
            }
            out+=c;
        }
        return out;
    }
};
using CMap=std::map<Text,Text,std::less<>>;
inline void increment(Text& key) {
    for (size_t j=key.size();j>0;--j) {
        key[j-1]=char(uint8_t(key[j-1])+1);
        if (key[j-1]) return;
    }
}
inline CMap cmap(View data,size_t& remaining) {
    CMap map;
    PdfTokens tokens{data};
    int kind=0;
    for (View t;!(t=tokens.next()).empty();) {
        if (t=="beginbfchar") {kind=1;continue;}
        if (t=="beginbfrange") {kind=2;continue;}
        if (t=="endbfchar" || t=="endbfrange") {kind=0;continue;}
        if (!kind || !t.starts_with('<')) continue;
        Text key=PdfTokens::bytes(t);
        Text hi=kind==1?key:PdfTokens::bytes(tokens.next());
        check(!key.empty() && key.size()<=4 && hi.size()==key.size() && key<=hi,"Invalid CMap code range");
        auto value=tokens.next();
        bool array=value=="[";
        Text dest=PdfTokens::bytes(array?tokens.next():value);
        while (true) {
            check(remaining>0 && !dest.empty() && dest.size()<=128,"Excessive PDF character map");
            --remaining;
            map[key]=utf16be(dest);
            if (key==hi) break;
            increment(key);
            if (array) dest=PdfTokens::bytes(tokens.next());
            else increment(dest);
        }
        if (array) check(tokens.next()=="]");
    }
    return map;
}
inline Text pdf_text(View data,const std::map<Text,const CMap*,std::less<>>& fonts) {
    PdfTokens tokens{data};
    Text out,part;
    const CMap* mapping=nullptr;
    bool inside=false;
    View prev;
    for (View t;!(t=tokens.next()).empty();) {
        if (t=="BT") {inside=true;part.clear();continue;}
        if (!inside) continue;
        if (t=="Tf") {
            auto i=fonts.find(prev);
            mapping=i!=fonts.end()?i->second:nullptr;
        } else if (t.front()=='/') prev=t;
        else if (t=="ET" || t=="T*" || t=="Td" || t=="TD" || t=="Tm") {
            if (!out.empty() && out.back()!='\n') append(out,"\n");
            if (t=="ET") inside=false;
            part.clear();
        } else if (t=="TJ" || t=="Tj" || t=="'" || t=="\"") {
            if (t=="'" || t=="\"") append(out,"\n");
            append(out,part);part.clear();
        } else if (t.front()=='(' || (t.front()=='<' && t!="<<")) {
            Text b=PdfTokens::bytes(t);
            if (b.starts_with("\xfe\xff")) {append(part,utf16be(b));continue;}
            View bytes=b;
            while (!bytes.empty()) {
                bool mapped=false;
                if (mapping) for (size_t n=std::min<size_t>(4,bytes.size());n>0;n--) {
                    auto it=mapping->find(bytes.substr(0,n));
                    if (it==mapping->end()) continue;
                    append(part,it->second);
                    bytes.remove_prefix(n);
                    mapped=true;
                    break;
                }
                if (!mapped) {
                    check(part.size()<limit-4,"PDF text too large");
                    utf8(part,uint8_t(bytes.front()));
                    bytes.remove_prefix(1);
                }
            }
        } else if (t.starts_with('-') && t.size()<10) {
            int gap=0;
            std::from_chars(t.data(),t.data()+t.size(),gap);
            if (gap<=-150 && !part.empty()) append(part," ");
        }
    }
    return out;
}

struct Pdf {
    struct Object {
        View dict,stream;
        std::map<View,std::vector<unsigned>,std::less<>> refs;
        bool page=false;
    };
    std::map<unsigned,Object> objects;
    std::vector<unsigned> pages;
    std::map<unsigned,CMap> maps;
    size_t budget=limit,remaining=262144,links=0;
    bool take(size_t n) {
        if (n>budget) return false;
        budget-=n;
        return true;
    }
    Text stream(unsigned id) {
        auto it=objects.find(id);
        check(it!=objects.end(),"PDF references a missing stream");
        auto& o=it->second;
        if (o.dict.find("/FlateDecode")!=View::npos) {
            Text text=inflate_bytes(o.stream,false,budget);
            check(take(text.size()));
            return text;
        }
        check(o.dict.find("/Filter")==View::npos && take(o.stream.size()),"Unsupported PDF stream filter or size");
        return Text(o.stream);
    }
    void collect(unsigned id,View dict,View data) {
        Object obj;
        obj.dict=dict;
        obj.stream=data;
        PdfTokens tokens{dict};
        View key,prev1,prev2;
        for (View t;!(t=tokens.next()).empty();) {
            if (t=="/Page" && prev1=="/Type") obj.page=true;
            if (t.starts_with('/')) key=t;
            if (t=="R" && !key.empty() && !prev2.empty() && std::isdigit(uint8_t(prev2.front()))) {
                check(++links<=262144,"Too many PDF references");
                obj.refs[key].push_back(num(prev2));
            }
            prev2=prev1;prev1=t;
        }
        if (obj.page) {
            check(pages.size()<600,"Too many PDF pages");
            pages.push_back(id);
        }
        check(objects.size()<100000,"Too many PDF objects");
        objects[id]=std::move(obj);
    }
    explicit Pdf(View bytes) {
        PdfTokens tokens{bytes};
        View prev1,prev2;
        for (View t;!(t=tokens.next()).empty();) {
            if (t=="/Encrypt") check(false,"Encrypted PDF not supported");
            if (t=="obj" && !prev2.empty()) {
                unsigned id=num(prev2);
                size_t start=tokens.pos;
                View tok;
                while (!(tok=tokens.next()).empty() && tok!="stream" && tok!="endobj") {}
                check(!tok.empty(),"Truncated PDF object");
                auto dict=bytes.substr(start,tokens.pos-start-tok.size());
                View data;
                if (tok=="stream") {
                    if (tokens.peek()=='\r') tokens.pos++;
                    if (tokens.peek()=='\n') tokens.pos++;
                    auto end=bytes.find("endstream",tokens.pos);
                    check(end!=View::npos,"Truncated PDF stream");
                    data=bytes.substr(tokens.pos,end-tokens.pos);
                    tokens.pos=end+9;
                }
                collect(id,dict,data);
                prev1=prev2={};
            } else {prev2=prev1;prev1=t;}
        }
        check(!objects.empty() && !pages.empty(),"No readable PDF pages");
        // Respect the order of the page tree when it is present.
        for (const auto& [id,obj]:objects) {
            if (!obj.refs.contains("/Pages")) continue;
            std::vector<unsigned> stack=obj.refs.at("/Pages"), ordered;
            std::set<unsigned> seen;
            while (!stack.empty()) {
                unsigned k=stack.back();stack.pop_back();
                check(seen.insert(k).second && objects.contains(k),"Malformed PDF page tree");
                const auto& child=objects.at(k);
                if (child.page) ordered.push_back(k);
                else if (child.refs.contains("/Kids")) {
                    auto& kids=child.refs.at("/Kids");
                    stack.insert(stack.end(),kids.rbegin(),kids.rend());
                }
            }
            if (!ordered.empty()) pages=std::move(ordered);
            break;
        }
    }
    Text extract() {
        Text out;
        int page=0;
        size_t walks=0;
        for (unsigned id:pages) {
            auto& o=objects.at(id);
            std::map<Text,const CMap*,std::less<>> fonts;
            std::vector<unsigned> todo{id};
            std::set<unsigned> seen;
            while (!todo.empty()) {
                unsigned n=todo.back();todo.pop_back();
                if (!objects.contains(n) || !seen.insert(n).second) continue;
                for (auto& [name,targets]:objects.at(n).refs) {
                    for (auto ref:targets) {
                        check(++walks<=1000000,"PDF resource limit");
                        if (name=="/Resources" || name=="/Parent" || name=="/Font") todo.push_back(ref);
                        else if (objects.contains(ref) && objects.at(ref).refs.contains("/ToUnicode")) {
                            unsigned map=objects.at(ref).refs.at("/ToUnicode").front();
                            if (!maps.contains(map)) maps[map]=cmap(stream(map),remaining);
                            fonts.emplace(name,&maps.at(map));
                        }
                    }
                }
            }
            Text text;
            if (o.refs.contains("/Contents")) {
                for (unsigned k:o.refs.at("/Contents")) append(text,pdf_text(stream(k),fonts));
            } else if (!o.stream.empty()) text=pdf_text(stream(id),fonts);
            ++page;
            append(out,"[page "+std::to_string(page)+(text.empty()?": no text]\n":"]\n"));
            append(out,text);
            append(out,"\n");
        }
        return out;
    }
};

inline Text clean(View data) {
    if (data.starts_with("\xef\xbb\xbf")) data.remove_prefix(3);
    Text out;
    int newlines=0,continuation=0;
    unsigned code=0,min_code=0;
    for (unsigned char c:data) {
        if (continuation) {
            check((c&0xc0)==128,"Expected UTF-8 document text");
            code=(code<<6)|(c&63);
            if (!--continuation) check(code>=min_code && code<=0x10ffff && (code<0xd800 || code>0xdfff),
                                      "Invalid UTF-8 in document");
        } else if (c>=128) {
            check(c>=194 && c<=244,"Expected UTF-8 document text");
            continuation=c<224?1:c<240?2:3;
            min_code=continuation==1?128:continuation==2?2048:65536;
            code=c&(0x7f>>(1+continuation));
        }
        if (c=='\r') continue;
        check(c>=32 || c=='\t' || c=='\n' || c=='\f',"Binary data is not a text document");
        if (c=='\n') {if (++newlines>2) continue;} else newlines=0;
        out+=char(c);
    }
    while (!out.empty() && std::isspace(uint8_t(out.back()))) out.pop_back();
    check(!continuation && !out.empty(),"Empty or invalid document text");
    return out;
}
} // namespace sf::doc

namespace sf {
inline std::string document_text(std::string_view bytes,std::string_view filename,std::string_view mime) {
    doc::check(!bytes.empty() && bytes.size()<=doc::limit,"Document must contain 1 byte to 64 MiB");
    std::string name(filename);
    for (char& c:name) c=char(std::tolower(uint8_t(c)));
    if (bytes.starts_with("%PDF-") || name.ends_with(".pdf") || mime=="application/pdf")
        return doc::clean(doc::Pdf(bytes).extract());
    if (bytes.starts_with("PK\003\004") || mime.find("openxmlformats")!=mime.npos ||
        name.ends_with(".docx") || name.ends_with(".pptx") || name.ends_with(".xlsx"))
        return doc::clean(doc::office(bytes));
    return doc::clean(bytes);
}
} // namespace sf
