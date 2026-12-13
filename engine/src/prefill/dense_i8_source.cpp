#include "strata/prefill/dense_i8_source.hpp"
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <hip/hip_runtime.h>

namespace strata::prefill::dense_i8 {

bool Source::open(const char* path, std::string& err) {
    close();
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) { err = std::string("cannot open ") + path; return false; }
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 12) { ::close(fd); err = "short file"; return false; }
    void* p = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) { err = "mmap failed"; return false; }
    base_ = (const int8_t*) p;
    bytes_ = (size_t) st.st_size;
    if (std::memcmp(base_, "DI8\0", 4) != 0) { err = "bad magic (expected DI8)"; close(); return false; }
    std::memcpy(&n_, base_ + 4, 4);
    size_t off = 12;
    for (int i = 0; i < n_; ++i) {
        if (off + 4 > bytes_) { err = "truncated directory"; close(); return false; }
        uint32_t nl = 0; std::memcpy(&nl, base_ + off, 4); off += 4;
        if (off + nl + 24 > bytes_) { err = "truncated directory"; close(); return false; }
        std::string name((const char*) base_ + off, nl); off += nl;
        uint32_t N = 0, K = 0; uint64_t doff = 0, soff = 0;
        std::memcpy(&N, base_ + off, 4); std::memcpy(&K, base_ + off + 4, 4);
        std::memcpy(&doff, base_ + off + 8, 8); std::memcpy(&soff, base_ + off + 16, 8);
        off += 24;
        if (doff + (uint64_t) N * K > bytes_ || soff + (uint64_t) N * 4 > bytes_) { err = "offsets out of range"; close(); return false; }
        idx_.emplace(std::move(name), Ent{(long long) N, (long long) K, (size_t) doff, (size_t) soff});
    }
    // Zero copy: this is a unified-memory APU, so registering the mapping makes it device-accessible and the kernel can
    // read the int8 weights where they are.  Copying 3.83 GB of weights a prefill instead costs 80-190 s at this part's
    // host-to-device rate, which is what made the first complete run take 247 s while the kernel itself took 345 ms.
    if (hipHostRegister((void*) base_, bytes_, hipHostRegisterMapped | hipHostRegisterReadOnly) != hipSuccess) {
        err = "hipHostRegister failed (the weights would have to be copied every call)";
        close();
        return false;
    }
    registered_ = true;
    return true;
}

void Source::close() {
    if (base_ && registered_) { (void) hipHostUnregister((void*) base_); registered_ = false; }
    if (base_) munmap((void*) base_, bytes_);
    base_ = nullptr; bytes_ = 0; n_ = 0; idx_.clear();
}

const int8_t* Source::weights(const char* name, long long expect_N, long long expect_K, const float*& scales) const {
    if (!base_) return nullptr;
    auto it = idx_.find(name);
    if (it == idx_.end()) return nullptr;
    if (it->second.N != expect_N || it->second.K != expect_K) return nullptr;
    scales = (const float*) (base_ + it->second.soff);
    return base_ + it->second.doff;
}

}  // namespace strata::prefill::dense_i8
