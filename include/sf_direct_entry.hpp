#pragma once
// Resolve template specializations at compile time including defaulted and
// deduced template arguments. The module and full argument list are part of
// the key, even for local kernels in anonymous namespaces.
#include "sf_gpu.hpp"
#include "direct_generated.hpp"
#include <string_view>
#include <algorithm>

// The existing host dispatch uses these two unqualified helpers.
using std::min;
using std::max;

namespace sf::gpu {
struct EntryKey {
    char data[192]{};
    std::size_t size = 0;
    constexpr void add(std::string_view s) {
        for (char c : s) data[size++] = c;
    }
    constexpr void add(bool v) { add(v ? std::string_view("true") : std::string_view("false")); }
    constexpr void add(int v) {
        if (v < 0) { data[size++] = '-'; v = -v; }
        if (v >= 10) add(v / 10);
        data[size++] = char('0' + v % 10);
    }
    template<class T> requires std::is_enum_v<T>
    constexpr void add(T v) { add(static_cast<int>(v)); }

    template<class T>
    constexpr void add(std::type_identity<T>) {
        if constexpr (std::is_same_v<T, float>) add(std::string_view("float"));
        else if constexpr (std::is_same_v<T, unsigned short>) add(std::string_view("unsignedshort"));
        else {
            // Named layout structs in anonymous namespaces. Only the final
            // component is used. Duplicate image keys are rejected offline.
            constexpr std::string_view sig = __PRETTY_FUNCTION__;
            constexpr auto start = sig.find("T = ") + 4;
            constexpr auto type = sig.substr(start, sig.find_first_of(";]", start) - start);
            constexpr auto pos = type.rfind("::");
            add(type.substr(pos == type.npos ? 0 : pos+2));
        }
    }
};
template<class... Ts>
static consteval unsigned entry(std::string_view name, Ts... args) {
    EntryKey k;
    k.add(name);
    if constexpr (sizeof...(Ts)) {
        k.data[k.size++] = '<';
        ((k.add(args), k.data[k.size++] = ','), ...);
        k.data[k.size-1] = '>';
    }
    return sf::image::index({k.data, k.size});
}
} // namespace sf::gpu
