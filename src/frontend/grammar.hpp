#pragma once

// Request-local byte grammar. Terminals are byte sets. At a token boundary
// the state is the set of possible continuation stacks. Interned transitions
// let siblings in the speculative tree reuse common prefixes without sharing
// mutable parser cursors.
#include "json.hpp"
#include "sf_tokenizer.hpp"
#include <algorithm>
#include <array>
#include <bitset>
#include <cctype>
#include <deque>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <unordered_map>

namespace sf::grammar {
using json::Value;
inline void require(bool ok, const char* why) {
    if (!ok) throw std::invalid_argument(why);
}

class Machine {
    using Bits = std::bitset<256>;
    using Seq = std::vector<int>;
    using Choices = std::vector<Seq>;
    std::vector<Bits> sets;
    std::vector<Choices> productions;
    std::map<std::string,int> names;
    size_t syntax_size = 0;
    struct Node {
        const Choices* stacks;
        std::array<int,256> next;
        explicit Node(const Choices* c): stacks(c) { next.fill(-2); }
    };
    std::map<Choices,int> intern;
    std::deque<Node> nodes;
    size_t state_size = 0;
    int root = -1;
    int term(const Bits& b) {
        require(sets.size()<65536 && b.any(), "Invalid grammar byte set or too many terminals");
        sets.push_back(b);
        return -int(sets.size());
    }
    int range(int lo,int hi) {
        Bits b;
        for (int i=lo;i<=hi;i++) b.set(i);
        return term(b);
    }
    int rule(Choices opts = {}) {
        for (const auto& seq : opts) syntax_size += seq.size();
        require(productions.size()<16384 && syntax_size < 131072,"Grammar is too large");
        productions.push_back(std::move(opts));
        return int(productions.size())-1;
    }
    int named(const std::string& name) {
        auto it=names.find(name);
        if (it!=names.end()) return it->second;
        return names[name]=rule();
    }
    int literal(std::string_view s) {
        Seq v;
        for (unsigned char c : s) v.push_back(range(c,c));
        return rule({std::move(v)});
    }
    int optional(int id) { return rule({{id},{}}); }
    int star(int id) {
        int i=rule();
        productions[i]={{id,i},{}};
        return i;
    }
    int repeat(int id,int lo,int hi) {
        require(lo>=0 && lo<=1024 && (hi==-1 || (hi>=lo && hi<=1024)), "Invalid grammar repetition bounds");
        Seq seq(lo,id);
        if (hi<0) seq.push_back(star(id));
        else if (hi>lo) {
            int tail=rule({{}});
            for (int i=lo;i<hi;i++) tail=rule({{id,tail},{}});
            seq.push_back(tail);
        }
        return rule({std::move(seq)});
    }
    // Expand references only until the next terminal. Depth, stack size and
    // work are bounded even for nullable cycles supplied by untrusted clients.
    int state(Choices work) {
        std::set<Seq> visited;
        Choices result;
        size_t bytes=0;
        while (!work.empty()) {
            Seq stack=std::move(work.back());
            work.pop_back();
            bytes+=stack.size()+1;
            require(bytes<65536 && visited.size()<2048 && stack.size()<=2048, "Grammar expansion limit");
            if (!visited.insert(stack).second) continue;
            if (stack.empty() || stack.back()<0) {
                result.push_back(std::move(stack));
                continue;
            }
            int id=stack.back();
            stack.pop_back();
            require(!productions[id].empty(),"Undefined grammar rule");
            for (const auto& seq : productions[id]) {
                require(work.size()<2048, "Ambiguous grammar");
                work.push_back(stack);
                work.back().insert(work.back().end(),seq.rbegin(),seq.rend());
            }
        }
        if (result.empty()) return -1;
        std::sort(result.begin(),result.end());
        if (auto hit=intern.find(result);hit!=intern.end()) return hit->second;
        size_t added=0;
        for (const auto& s : result) added+=s.size()+1;
        require(nodes.size()<8192 && state_size+added<524288, "Grammar state limit");
        auto it=intern.try_emplace(std::move(result),int(nodes.size())).first;
        nodes.emplace_back(&it->first);
        state_size+=added;
        return it->second;
    }
    void start(int id) {
        for (const auto& opts: productions) require(!opts.empty(),"Undefined grammar reference");
        root=state({{id}});
        require(root>=0,"Empty or left-recursive grammar");
    }
    int advance(int s,unsigned char c) {
        int& to=nodes[s].next[c];
        if (to!=-2) return to;
        Choices work;
        for (const auto& path : *nodes[s].stacks) {
            if (!path.empty() && sets[-path.back()-1][c])
                work.emplace_back(path.begin(),path.end()-1);
        }
        return to=state(std::move(work));
    }

    struct Reader {
        Machine& m;
        std::string_view text;
        size_t pos=0;
        char peek() const { return pos<text.size()?text[pos]:0; }
        char get() {
            require(pos<text.size(),"Unexpected end of grammar");
            return text[pos++];
        }
        void space() {
            while (peek()==' ' || peek()=='\t' || peek()=='\r') ++pos;
        }
        void gap() {
            while (true) {
                space();
                if (peek()=='#') while (peek() && peek()!='\n') ++pos;
                if (peek()!='\n') break;
                ++pos;
            }
        }
        std::string name() {
            size_t p=pos;
            while (std::isalnum(static_cast<unsigned char>(peek())) || peek()=='_' || peek()=='-') ++pos;
            require(pos>p,"Expected a grammar rule name");
            return std::string(text.substr(p,pos-p));
        }
        int count() {
            require(peek()>='0' && peek()<='9',"Expected a repetition count");
            int n=0;
            while (peek()>='0' && peek()<='9') {
                n=n*10+(get()-'0');
                require(n<=1024,"Too many repetitions");
            }
            return n;
        }
        int character() {
            unsigned char c=get();
            if (c!='\\') return c;
            c=get();
            if (c=='n') return 10;
            if (c=='r') return 13;
            if (c=='t') return 9;
            if (c=='x' || c=='u') {
                int v=0;
                for (int i=0;i<(c=='x'?2:4);i++) {
                    auto d=static_cast<unsigned char>(get());
                    require(std::isxdigit(d),"Invalid hex escape");
                    v=v*16+(d<='9'?d-'0':std::tolower(d)-'a'+10);
                }
                return v;
            }
            return c;
        }
        int expression(int depth) {
            require(depth<=100,"GBNF group nesting exceeds 100");
            Choices choices(1);
            while (true) {
                if (depth) gap(); else space();
                if (peek()=='\n' || peek()=='#' || !peek() || peek()==')') break;
                if (peek()=='|') {
                    get(); gap();
                    choices.emplace_back();
                    continue;
                }
                int id;
                if (peek()=='(') {
                    get();
                    id=expression(depth+1);
                    require(get()==')',"Expected closing parenthesis");
                } else if (peek()=='"') {
                    get();
                    std::string s;
                    while (peek()!='"') {
                        bool uni=text.substr(pos,2)=="\\u";
                        int c=character();
                        if (!uni || c<128) s+=char(c);
                        else {
                            require(c<0xd800 || c>0xdfff,"Invalid Unicode literal");
                            if (c>=2048) s+=char(224|(c>>12));
                            s+=char((c>=2048?128:192)|((c>>6)&63));
                            s+=char(128|(c&63));
                        }
                    }
                    get();
                    id=m.literal(s);
                } else if (peek()=='[') {
                    get();
                    bool invert=peek()=='^';
                    if (invert) get();
                    Bits b;
                    while (peek()!=']') {
                        int lo=character(),hi=lo;
                        if (peek()=='-' && text.substr(pos,2)!="-]") { get(); hi=character(); }
                        require(lo<=hi && hi<=255,"Invalid byte range");
                        for (int i=lo;i<=hi;i++) b.set(i);
                    }
                    get();
                    id=m.term(invert?~b:b);
                } else if (peek()=='.') {
                    get();
                    id=m.range(0,255);
                } else id=m.named(name());
                if (peek()=='?') { get(); id=m.optional(id); }
                else if (peek()=='*') { get(); id=m.star(id); }
                else if (peek()=='+') { get(); id=m.repeat(id,1,-1); }
                else if (peek()=='{') {
                    get(); space();
                    int lo=count(),hi=lo;
                    space();
                    if (peek()==',') {
                        get(); space();
                        hi=peek()=='}'?-1:count();
                        space();
                    }
                    require(get()=='}',"Expected closing brace");
                    id=m.repeat(id,lo,hi);
                }
                choices.back().push_back(id);
            }
            return m.rule(std::move(choices));
        }
        void parse() {
            gap();
            while (pos<text.size()) {
                int id=m.named(name());
                space();
                require(text.substr(pos,3)=="::=" && m.productions[id].empty(),"Expected a unique GBNF rule with ::=");
                pos+=3;
                gap();
                int expr=expression(0);
                m.productions[id]={{expr}};
                gap();
            }
        }
    };

public:
    void gbnf(std::string_view text) {
        require(!text.empty() && text.size()<=65536,"Invalid grammar length");
        Reader{*this,text}.parse();
        start(named("root"));
    }
    int initial() const { return root; }
    bool accepting(int s) const { return s>=0 && nodes[s].stacks->front().empty(); }
    int consume(int s,std::string_view bytes) {
        for (unsigned char c : bytes) {
            if (s<0) break;
            s=advance(s,c);
        }
        return s;
    }
    bool accepts(std::string_view bytes) { return accepting(consume(root,bytes)); }

private:
    int string_char=-1,raw_char=-1,str=-1,number=-1,integer=-1,any=-1,obj=-1,ws=-1;
    int colon=-1,comma=-1,quote=-1;
    void primitives() {
        ws=optional(literal(" "));
        colon=rule({{literal(":"),ws}});
        comma=rule({{literal(","),ws}});
        quote=literal("\"");
        Bits normal;
        for (int c=32;c<=126;c++) if (c!='"' && c!='\\') normal.set(c);
        Bits escape;
        for (auto c : std::string("\"\\/bfnrt")) escape.set(c);
        int trail=range(128,191);
        int utf=rule({{range(194,223),trail},{range(224,224),range(160,191),trail},
                      {range(225,236),trail,trail},{range(237,237),range(128,159),trail},
                      {range(238,239),trail,trail},{range(240,240),range(144,191),trail,trail},
                      {range(241,243),trail,trail,trail},{range(244,244),range(128,143),trail,trail}});
        string_char=rule({{term(normal)},{utf},{literal("\\"),term(escape)}});
        normal.set('"'); normal.set('\\'); normal.reset('<');
        raw_char=rule({{term(normal)},{utf}});
        str=rule({{quote,star(string_char),quote}});
        int digit=range('0','9');
        int digits=rule({{digit,star(digit)}});
        int nat=rule({{literal("0")},{range('1','9'),star(digit)}});
        integer=rule({{optional(literal("-")),nat}});
        int exp=rule({{rule({{literal("e")},{literal("E")}}),optional(rule({{literal("+")},{literal("-")}})),digits}});
        number=rule({{integer,optional(rule({{literal("."),digits}})),optional(exp)}});
        any=rule();
        int pair=rule({{str,colon,any}});
        obj=rule({{literal("{"),optional(rule({{pair,star(rule({{comma,pair}}))}})),literal("}")}});
        int arr=rule({{literal("["),optional(rule({{any,star(rule({{comma,any}}))}})),literal("]")}});
        productions[any]={{str},{number},{obj},{arr},{literal("null")},{literal("true")},{literal("false")}};
    }
    static int bound(const Value& v,const char* key,int d) {
        const Value* p=v.find(key);
        if (!p) return d;
        require(p->is_int() && p->as_int()>=0 && p->as_int()<=1024, "Schema bound must be in [0,1024]");
        return int(p->as_int());
    }
    static const Value& ref(const Value& root,std::string_view path) {
        require(path.starts_with("#/"),"Only local schema references are supported");
        path.remove_prefix(2);
        const Value* v=&root;
        while (true) {
            auto sep=path.find('/');
            std::string key;
            auto part=path.substr(0,sep);
            for (size_t i=0;i<part.size();i++) {
                if (part[i]=='~' && i+1<part.size()) {
                    char c=part[++i];
                    require(c=='0' || c=='1',"Invalid JSON pointer");
                    key+=c=='0'?'~':'/';
                } else key+=part[i];
            }
            v=v->find(key);
            require(v!=nullptr,"Unresolved schema reference");
            if (sep==std::string_view::npos) break;
            path.remove_prefix(sep+1);
        }
        return *v;
    }
    static bool compatible(std::string_view type,const Value& v) {
        return type.empty() || (type=="string" && v.is_string()) || (type=="number" && v.is_number()) ||
               (type=="integer" && v.is_int()) || (type=="boolean" && v.is_bool()) ||
               (type=="null" && v.is_null()) || (type=="object" && v.is_object()) ||
               (type=="array" && v.is_array());
    }
    // Generate only canonical property order. The two suffix states distinguish
    // whether a preceding optional field emitted its comma.
    int fields(const Value& root,const Value& s,int d,bool xml) {
        const auto& p=s.get("properties");
        require((!s.contains("properties") || p.is_object()) && p.size()<=256,"Expected up to 256 properties");
        std::set<std::string> required;
        require(!s.contains("required") || s.get("required").is_array(),"required must be an array");
        for (const auto& v : s.get("required").as_array()) {
            require(v.is_string() && p.contains(v.as_string()),"Required field missing from properties");
            required.insert(v.as_string());
        }
        int absent=rule({{}}), present=absent;
        std::set<std::string> seen;
        for (auto it=p.as_object().rbegin();it!=p.as_object().rend();++it) {
            const auto& [k,v]=*it;
            require(seen.insert(k).second,"Duplicate property");
            int value=schema_rule(root,v,d+1,xml);
            int field;
            if (xml) {
                require(!k.empty() && k.find_first_of("<>\r\n")==std::string::npos,"Invalid parameter name");
                field=rule({{literal("<parameter="+k+">\n"),value,literal("\n</parameter>\n")}});
            } else field=rule({{literal(Value(k).dump()),colon,value}});
            Choices start={{field,present}};
            Choices rest=xml?start:Choices{{comma,field,present}};
            if (!required.count(k)) {
                start.push_back({absent});
                rest.push_back({present});
            }
            absent=rule(std::move(start)); present=rule(std::move(rest));
        }
        return absent;
    }
    int decimal(std::string lo,std::string hi) {
        require(!lo.empty() && lo.size()==hi.size(),"Invalid decimal interval");
        if (lo==hi) return literal(lo);
        if (lo.size()==1) return range(lo[0],hi[0]);
        if (lo[0]==hi[0]) return rule({{literal(lo.substr(0,1)),decimal(lo.substr(1),hi.substr(1))}});
        auto n=lo.size()-1;
        // A whole suffix interval collapses to independent digits.
        if (lo.substr(1)==std::string(n,'0') && hi.substr(1)==std::string(n,'9'))
            return rule({{range(lo[0],hi[0]),repeat(range('0','9'),int(n),int(n))}});
        Choices ways;
        ways.push_back({literal(lo.substr(0,1)),decimal(lo.substr(1),std::string(n,'9'))});
        ways.push_back({literal(hi.substr(0,1)),decimal(std::string(n,'0'),hi.substr(1))});
        if (hi[0]>lo[0]+1) ways.push_back({range(lo[0]+1,hi[0]-1),repeat(range('0','9'),int(n),int(n))});
        return rule(std::move(ways));
    }
    int interval(const Value& s) {
        auto endpoint=[&](const char* key,int64_t fallback) {
            auto* p=s.find(key);
            if (!p) return fallback;
            require(p->is_int(),"Integer bounds required");
            return p->as_int();
        };
        int64_t lo=endpoint("minimum",INT64_MIN),hi=endpoint("maximum",INT64_MAX);
        require(lo<=hi,"Empty numeric interval");
        Choices opts;
        auto side=[&](uint64_t a,uint64_t b,bool neg) {
            for (uint64_t next=10; a<=b;) {
                if (a<next) {
                    int id=decimal(std::to_string(a),std::to_string(std::min(next-1,b)));
                    opts.push_back(neg?Seq{literal("-"),id}:Seq{id});
                    a=next;
                }
                if (next>UINT64_MAX/10) break;
                next*=10;
            }
        };
        if (hi>=0) side(std::max<int64_t>(lo,0),hi,false);
        if (lo<0) side(0-uint64_t(std::min<int64_t>(hi,-1)),0-uint64_t(lo),true);
        return rule(std::move(opts));
    }
    int schema_rule(const Value& root,const Value& s,int d,bool raw=false) {
        require(d<64 && s.is_object(),"Expected a finite JSON schema object");
        for (const auto& [key,v]:s.as_object()) {
            static const std::set<std::string,std::less<>> keys={
                "$ref","$defs","definitions","$id","$schema","title","description","default","examples","example",
                "type","properties","required","additionalProperties","items","minItems","maxItems","enum","const",
                "minimum","maximum","minLength","maxLength","anyOf","oneOf","nullable","format","deprecated","$comment"};
            require(keys.contains(key),"Unsupported JSON schema constraint");
        }
        if (s.contains("$ref")) {
            require(!s.contains("type") && !s.contains("properties"),"Unsupported sibling constraint on $ref");
            return schema_rule(root,ref(root,s.get("$ref").as_string()),d+1,raw);
        }
        if (s.get("type").is_array()) {
            Choices ways;
            for (const auto& t:s.get("type").as_array()) {
                require(t.is_string(),"Invalid schema type union");
                Value sub=s; sub.set("type",t);
                ways.push_back({schema_rule(root,sub,d+1,raw)});
            }
            require(!ways.empty(),"Empty schema type union");
            return rule(std::move(ways));
        }
        const auto& type=s.get("type").as_string();
        require(!s.contains("type") || !type.empty(),"Invalid schema type");
        if (s.contains("anyOf") || s.contains("oneOf")) {
            const auto& opts=s.get(s.contains("anyOf")?"anyOf":"oneOf");
            require(opts.is_array() && opts.size()>0 && opts.size()<=128,"Invalid schema choice");
            Choices ways;
            std::set<std::string> types;
            for (const auto& v:opts.as_array()) {
                if (s.contains("oneOf")) {
                    auto t=v.get("type").as_string();
                    if (t=="integer") t="number";
                    require(!t.empty() && types.insert(t).second,"oneOf requires disjoint types");
                }
                require(type.empty() || v.get("type").as_string()==type,"Incompatible schema choice");
                ways.push_back({schema_rule(root,v,d+1,raw)});
            }
            return rule(std::move(ways));
        }
        if (s.contains("const") || s.contains("enum")) {
            Choices opts;
            auto add=[&](const Value& v) {
                require(compatible(type,v),"Enum value has wrong type");
                if (v.is_number()) {
                    require(v.as_double()>=s.get("minimum").as_double(-INFINITY) &&
                            v.as_double()<=s.get("maximum").as_double(INFINITY),"Invalid enum bounds");
                }
                if (v.is_string()) {
                    int n=0;
                    for (unsigned char c:v.as_string()) n+=(c&192)!=128;
                    require(n>=bound(s,"minLength",0) && n<=bound(s,"maxLength",INT32_MAX),"Invalid enum length");
                }
                if (raw && v.is_string()) require(v.as_string().find('<')==std::string::npos,"Invalid tool enum");
                opts.push_back({literal(raw && v.is_string()?v.as_string():v.dump())});
            };
            if (s.contains("const")) add(s.get("const"));
            else for (const auto& v:s.get("enum").as_array()) add(v);
            require(!opts.empty(),"Empty enum");
            return rule(std::move(opts));
        }
        if (type=="object" || s.contains("properties")) {
            if (!s.contains("properties") && !s.contains("required") &&
                (!s.contains("additionalProperties") || s.get("additionalProperties").as_bool())) return obj;
            int body=fields(root,s,d,false);
            return rule({{literal("{"),body,literal("}")}});
        }
        if (type=="array") {
            int lo=bound(s,"minItems",0),hi=bound(s,"maxItems",-1);
            require(hi<0 || hi>=lo,"Invalid array bounds");
            if (hi==0) return literal("[]");
            int item=s.contains("items")?schema_rule(root,s.get("items"),d+1):any;
            int rest=repeat(rule({{comma,item}}),std::max(lo-1,0),hi<0?-1:hi-1);
            int list=rule({{item,rest}});
            if (!lo) list=optional(list);
            return rule({{literal("["),list,literal("]")}});
        }
        if (type=="string") {
            int body=repeat(raw?raw_char:string_char,bound(s,"minLength",0),bound(s,"maxLength",-1));
            return raw?body:rule({{quote,body,quote}});
        }
        if (type=="integer" || type=="number") {
            if (s.contains("minimum") || s.contains("maximum")) return interval(s);
            return type=="integer"?integer:number;
        }
        if (type=="boolean") return rule({{literal("true")},{literal("false")}});
        if (type=="null") return literal("null");
        require(type.empty(),"Unsupported schema type");
        return any;
    }

    // Each bitset is 31 KiB for Qwen4. Cache only a small set of recent
    // cursors per request. Empty and reserved tokens never stand for epsilon.
    std::unordered_map<int,std::vector<uint64_t>> masks;
public:
    void json_object() { primitives(); start(obj); }
    void schema(const Value& s) {
        primitives();
        start(schema_rule(s,s,0));
    }
    void tools(const Value& tools,std::string_view forced_name={}) {
        primitives();
        Choices calls;
        for (const auto& t:tools.as_array()) {
            const auto& fn=t.get("function").is_object()?t.get("function"):t;
            auto name=fn.get("name").as_string();
            if (!forced_name.empty() && forced_name!=name) continue;
            require(!name.empty() && name.find_first_of("<>\r\n")==std::string::npos,"Invalid function name");
            auto s=fn.contains("parameters")?fn.get("parameters"):fn.get("input_schema");
            if (s.is_null()) s=Value::object();
            require(s.is_object(),"Invalid function parameters");
            calls.push_back({literal("<tool_call>\n<function="+name+">\n"),fields(s,s,0,true),
                             literal("</function>\n</tool_call>")});
        }
        require(!calls.empty(),"No matching tool");
        start(rule(std::move(calls)));
    }
    bool mask(const Tokenizer& tok,int cursor,std::span<float> scores,bool tool=false) {
        if (cursor<0) return false;
        if (masks.size()>=64 && !masks.contains(cursor)) masks.clear();
        auto it=masks.find(cursor);
        if (it==masks.end()) {
            std::vector<uint64_t> mask((scores.size()+63)/64);
            for (int v=0;v<int(scores.size());++v) {
                auto bytes=tok.token_bytes(v);
                bool ok;
                if (Tokenizer::is_qwen4_stop_token(v)) ok=accepting(cursor);
                else if (bytes.empty() || (v>=kQwen4NormalTokens && !(tool && (v==kToolCallOpenId || v==kToolCallCloseId)))) ok=false;
                else ok=consume(cursor,bytes)>=0;
                if (ok) mask[v/64]|=1ULL<<(v%64);
            }
            it=masks.emplace(cursor,std::move(mask)).first;
        }
        const auto& mask=it->second;
        require(mask.size()==(scores.size()+63)/64,"Inconsistent vocabulary size");
        bool legal=false;
        for (size_t i=0;i<scores.size();++i) {
            if (!(mask[i/64] & (1ULL<<(i%64)))) scores[i]=-INFINITY;
            else legal|=std::isfinite(scores[i]);
        }
        return legal;
    }
};
} // namespace sf::grammar
