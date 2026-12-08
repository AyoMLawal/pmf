#include "pmf/bpl/image.hpp"

#include <png.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>

namespace pmf::bpl {

static uint8_t greyOf(double r, double g, double b) {
    // rgb2gray coefficients
    double v = 0.298936021293775 * r + 0.587043074451121 * g + 0.114020904255103 * b;
    return uint8_t(std::clamp(std::lround(v), 0L, 255L));
}

static U8Img readBmp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::vector<unsigned char> b((std::istreambuf_iterator<char>(in)), {});
    if (b.size() < 54 || b[0] != 'B' || b[1] != 'M') throw std::runtime_error("not a BMP: " + path);
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, &b[o], 4); return v; };
    auto i32 = [&](size_t o) { int32_t v; std::memcpy(&v, &b[o], 4); return v; };
    auto u16 = [&](size_t o) { uint16_t v; std::memcpy(&v, &b[o], 2); return v; };
    uint32_t off = u32(10);
    int w = i32(18), h = i32(22);
    int bpp = u16(28);
    if (u32(30) != 0) throw std::runtime_error("compressed BMP not supported: " + path);
    bool bottomUp = h > 0;
    h = std::abs(h);
    int stride = ((w * bpp + 31) / 32) * 4;
    U8Img img(h, w);
    for (int y = 0; y < h; ++y) {
        int row = bottomUp ? h - 1 - y : y;
        const unsigned char* p = &b[off + size_t(y) * stride];
        for (int x = 0; x < w; ++x) {
            if (bpp == 8) img(row, x) = p[x];  // imread returns palette indices
            else if (bpp == 24 || bpp == 32) {
                int k = bpp / 8;
                img(row, x) = greyOf(p[x * k + 2], p[x * k + 1], p[x * k]);
            } else throw std::runtime_error("unsupported BMP depth");
        }
    }
    return img;
}

static U8Img readPng(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("cannot open " + path);
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png_create_info_struct(png);
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        std::fclose(fp);
        throw std::runtime_error("PNG decode error: " + path);
    }
    png_init_io(png, fp);
    png_read_info(png, info);
    int w = png_get_image_width(png, info), h = png_get_image_height(png, info);
    int ct = png_get_color_type(png, info), bd = png_get_bit_depth(png, info);
    if (bd == 16) png_set_strip_16(png);
    if (ct == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (ct == PNG_COLOR_TYPE_GRAY && bd < 8) png_set_expand_gray_1_2_4_to_8(png);
    png_read_update_info(png, info);
    int ch = png_get_channels(png, info);
    std::vector<png_byte> buf(size_t(png_get_rowbytes(png, info)) * h);
    std::vector<png_bytep> rows(h);
    for (int y = 0; y < h; ++y) rows[y] = buf.data() + size_t(y) * png_get_rowbytes(png, info);
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    U8Img img(h, w);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const png_byte* p = rows[y] + size_t(x) * ch;
            // imread drops the alpha channel; colour images go through rgb2gray
            img(y, x) = (ch >= 3) ? greyOf(p[0], p[1], p[2]) : p[0];
        }
    return img;
}

U8Img readGrey(const std::string& path) {
    std::string ext = path.substr(path.find_last_of('.') + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    if (ext == "bmp") return readBmp(path);
    if (ext == "png") return readPng(path);
    throw std::runtime_error("unsupported image type: " + path);
}

// --- imresize (bicubic) ---
static double cubic(double x) {
    double a = std::abs(x), a2 = a * a, a3 = a2 * a;
    return (1.5 * a3 - 2.5 * a2 + 1) * (a <= 1) + (-0.5 * a3 + 2.5 * a2 - 4 * a + 2) * ((1 < a) && (a <= 2));
}

struct Contrib { std::vector<std::vector<int>> idx; std::vector<std::vector<double>> w; };

static Contrib contributions(int inLen, int outLen, double scale) {
    const bool aa = scale < 1;
    const double width = aa ? 4.0 / scale : 4.0;
    auto h = [&](double x) { return aa ? scale * cubic(scale * x) : cubic(x); };
    const int P = int(std::ceil(width)) + 2;
    Contrib c;
    c.idx.resize(outLen);
    c.w.resize(outLen);
    for (int i = 1; i <= outLen; ++i) {
        double u = i / scale + 0.5 * (1 - 1 / scale);
        double left = std::floor(u - width / 2);
        double sum = 0;
        std::vector<double> w(P);
        std::vector<int> ix(P);
        for (int j = 0; j < P; ++j) {
            double id = left + j;
            w[j] = h(u - id);
            sum += w[j];
            // mirror out-of-range indices: aux = [1:in, in:-1:1]
            long k = long(id) - 1;
            long m = 2L * inLen;
            k = ((k % m) + m) % m;
            ix[j] = int(k < inLen ? k : m - 1 - k);
        }
        for (auto& x : w) x /= sum;
        c.idx[i - 1] = ix;
        c.w[i - 1] = w;
    }
    return c;
}

static Img<double> resizeDim(const Img<double>& in, int dim, int outLen, double scale, bool roundU8) {
    int inLen = dim == 0 ? in.rows : in.cols;
    Contrib c = contributions(inLen, outLen, scale);
    Img<double> out(dim == 0 ? outLen : in.rows, dim == 0 ? in.cols : outLen);
    for (int o = 0; o < outLen; ++o) {
        const auto& ix = c.idx[o];
        const auto& w = c.w[o];
        int other = dim == 0 ? in.cols : in.rows;
        for (int t = 0; t < other; ++t) {
            double s = 0;
            for (size_t j = 0; j < ix.size(); ++j) s += w[j] * (dim == 0 ? in(ix[j], t) : in(t, ix[j]));
            if (roundU8) s = double(std::clamp(std::lround(s), 0L, 255L));
            if (dim == 0) out(o, t) = s; else out(t, o) = s;
        }
    }
    return out;
}

U8Img imresizeU8(const U8Img& in, int outRows, int outCols, double scaleR, double scaleC) {
    Img<double> a(in.rows, in.cols);
    for (size_t i = 0; i < in.d.size(); ++i) a.d[i] = in.d[i];
    // dimensions are resized in order of increasing scale (ties: rows first)
    if (scaleC < scaleR) {
        a = resizeDim(a, 1, outCols, scaleC, true);
        a = resizeDim(a, 0, outRows, scaleR, true);
    } else {
        a = resizeDim(a, 0, outRows, scaleR, true);
        a = resizeDim(a, 1, outCols, scaleC, true);
    }
    U8Img o(a.rows, a.cols);
    for (size_t i = 0; i < a.d.size(); ++i) o.d[i] = uint8_t(a.d[i]);
    return o;
}

BImg imresizeLogical(const BImg& in, double scale) {
    U8Img u(in.rows, in.cols);
    for (size_t i = 0; i < in.d.size(); ++i) u.d[i] = in.d[i] ? 255 : 0;
    int r = int(std::ceil(scale * in.rows)), c = int(std::ceil(scale * in.cols));
    U8Img o = imresizeU8(u, r, c, scale, scale);
    BImg b(r, c);
    for (size_t i = 0; i < o.d.size(); ++i) b.d[i] = o.d[i] > 128;
    return b;
}

// --- bwmorph ---
// 8-neighbourhood in the ring order x1..x8 of Lam, Lee & Suen (E, NE, N, NW, W, SW, S, SE)
static const int kDr[8] = {0, -1, -1, -1, 0, 1, 1, 1};
static const int kDc[8] = {1, 1, 0, -1, -1, -1, 0, 1};

static void ring(const BImg& I, int r, int c, int x[8]) {
    for (int k = 0; k < 8; ++k) x[k] = I.get(r + kDr[k], c + kDc[k], 0) ? 1 : 0;
}

BImg bwFill(const BImg& I) {
    BImg o = I;
    for (int c = 0; c < I.cols; ++c)
        for (int r = 0; r < I.rows; ++r) {
            if (I(r, c)) continue;
            int x[8];
            ring(I, r, c, x);
            bool all = true;
            for (int k = 0; k < 8; ++k) all = all && x[k];
            if (all) o(r, c) = 1;
        }
    return o;
}

BImg bwThin(const BImg& in) {
    BImg I = in;
    for (auto& v : I.d) v = v ? 1 : 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int pass = 0; pass < 2; ++pass) {
            BImg next = I;
            for (int c = 0; c < I.cols; ++c)
                for (int r = 0; r < I.rows; ++r) {
                    if (!I(r, c)) continue;
                    int x[9];
                    ring(I, r, c, x);
                    x[8] = x[0];
                    auto X = [&](int i) { return x[(i - 1) % 8]; };  // 1-based, x9 = x1
                    int XH = 0;
                    for (int i = 1; i <= 4; ++i) XH += (!X(2 * i - 1) && (X(2 * i) || X(2 * i + 1))) ? 1 : 0;
                    if (XH != 1) continue;
                    int n1 = 0, n2 = 0;
                    for (int k = 1; k <= 4; ++k) {
                        n1 += (X(2 * k - 1) || X(2 * k)) ? 1 : 0;
                        n2 += (X(2 * k) || X(2 * k + 1)) ? 1 : 0;
                    }
                    int mn = std::min(n1, n2);
                    if (mn < 2 || mn > 3) continue;
                    bool g3 = pass == 0 ? !((X(2) || X(3) || !X(8)) && X(1)) : !((X(6) || X(7) || !X(4)) && X(5));
                    if (!g3) continue;
                    next(r, c) = 0;
                    changed = true;
                }
            I = next;
        }
    }
    return I;
}

BImg bwEndpoints(const BImg& I) {
    // On pixels with one 8-connected neighbour, or two neighbours that touch
    // each other (the end points that 'thin' preserves). With only the first
    // condition, trace_graph would hit dead ends ("no neighbors to continue
    // path") on ~5% of MNIST training digits, which the MATLAB code never does.
    BImg o(I.rows, I.cols);
    for (int c = 0; c < I.cols; ++c)
        for (int r = 0; r < I.rows; ++r) {
            if (!I(r, c)) continue;
            int x[8];
            ring(I, r, c, x);
            int n = 0;
            for (int k = 0; k < 8; ++k) n += x[k];
            bool end = n == 1;
            if (n == 2) for (int k = 0; k < 8; ++k) end = end || (x[k] && x[(k + 1) % 8]);
            o(r, c) = end;
        }
    return o;
}

std::vector<std::vector<int>> bwConnComp(const BImg& I, int conn) {
    std::vector<int> seen(I.d.size(), 0);
    std::vector<std::vector<int>> comps;
    for (int c = 0; c < I.cols; ++c)
        for (int r = 0; r < I.rows; ++r) {
            int lin = c * I.rows + r;
            if (!I.d[lin] || seen[lin]) continue;
            std::vector<int> comp, stack{lin};
            seen[lin] = 1;
            while (!stack.empty()) {
                int p = stack.back();
                stack.pop_back();
                comp.push_back(p);
                int pr = p % I.rows, pc = p / I.rows;
                for (int dr = -1; dr <= 1; ++dr)
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (!dr && !dc) continue;
                        if (conn == 4 && dr && dc) continue;
                        int qr = pr + dr, qc = pc + dc;
                        if (qr < 0 || qc < 0 || qr >= I.rows || qc >= I.cols) continue;
                        int q = qc * I.rows + qr;
                        if (I.d[q] && !seen[q]) { seen[q] = 1; stack.push_back(q); }
                    }
            }
            std::sort(comp.begin(), comp.end());
            comps.push_back(comp);
        }
    return comps;
}

Img<int> bwLabel(const BImg& I, int conn) {
    Img<int> L(I.rows, I.cols, 0);
    auto comps = bwConnComp(I, conn);
    for (size_t k = 0; k < comps.size(); ++k)
        for (int p : comps[k]) L.d[p] = int(k) + 1;
    return L;
}

}  // namespace pmf::bpl
