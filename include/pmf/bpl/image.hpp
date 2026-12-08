// Image types and the MATLAB Image Processing Toolbox functions the BPL code
// needs: imread (BMP/PNG), rgb2gray, imresize (bicubic), padarray,
// bwmorph (fill/thin/endpoints), applylut-style 3x3 rules, bwconncomp, bwlabel.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace pmf::bpl {

// Column-major images, 1 channel (index (r, c) is MATLAB (r+1, c+1)).
template <class T>
struct Img {
  int rows = 0, cols = 0;
  std::vector<T> d;
  Img() = default;
  Img(int r, int c, T v = T()) : rows(r), cols(c), d(size_t(r) * c, v) {}
  T& operator()(int r, int c) { return d[size_t(c) * rows + r]; }
  const T& operator()(int r, int c) const { return d[size_t(c) * rows + r]; }
  T get(int r, int c, T outside = T()) const {
    return (r < 0 || c < 0 || r >= rows || c >= cols) ? outside : (*this)(r, c);
  }
  size_t count() const {
    size_t n = 0;
    for (auto v : d) n += (v != T());
    return n;
  }
};
using BImg = Img<uint8_t>;   // logical (0/1)
using U8Img = Img<uint8_t>;  // uint8 grey
using DImg = Img<double>;

// imread + rgb2gray for 8-bit BMP (indexed or RGB) and PNG files.
U8Img readGrey(const std::string& path);
// imresize with the default bicubic kernel (antialiasing when shrinking).
U8Img imresizeU8(const U8Img& in, int outRows, int outCols, double scaleR,
                 double scaleC);
BImg imresizeLogical(const BImg& in, double scale);  // imresize(logical, scale)
template <class T>
Img<T> padarray(const Img<T>& in, int pr, int pc) {
  Img<T> o(in.rows + 2 * pr, in.cols + 2 * pc);
  for (int c = 0; c < in.cols; ++c)
    for (int r = 0; r < in.rows; ++r) o(r + pr, c + pc) = in(r, c);
  return o;
}

BImg bwFill(const BImg& I);       // bwmorph(I,'fill')
BImg bwThin(const BImg& I);       // bwmorph(I,'thin',inf)
BImg bwEndpoints(const BImg& I);  // bwmorph(I,'endpoints')
// bwconncomp(I, conn).PixelIdxList (column-major linear indices, ascending)
std::vector<std::vector<int>> bwConnComp(const BImg& I, int conn);
Img<int> bwLabel(const BImg& I, int conn);

}  // namespace pmf::bpl
