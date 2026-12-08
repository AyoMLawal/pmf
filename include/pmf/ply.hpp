// Minimal PLY reader/writer (replaces MATLAB pcread / pcwrite / pcdownsample).
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

#include "pmf/common.hpp"

namespace pmf {

// Reads the x, y, z vertex properties of an ascii or binary_little_endian PLY.
inline Cloud readPly(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::string line, format;
    long nVertex = -1;
    bool inVertex = false;
    struct Prop { std::string type, name; };
    std::vector<Prop> props;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ss(line);
        std::string kw;
        ss >> kw;
        if (kw == "format") ss >> format;
        else if (kw == "element") {
            std::string name; long n;
            ss >> name >> n;
            inVertex = (name == "vertex");
            if (inVertex) nVertex = n;
            else if (nVertex < 0) throw std::runtime_error("PLY: vertex must be first element");
        } else if (kw == "property" && inVertex) {
            Prop p; ss >> p.type;
            if (p.type == "list") throw std::runtime_error("PLY: list in vertex element");
            ss >> p.name;
            props.push_back(p);
        } else if (kw == "end_header") break;
    }
    auto size = [](const std::string& t) -> int {
        if (t == "char" || t == "uchar" || t == "int8" || t == "uint8") return 1;
        if (t == "short" || t == "ushort" || t == "int16" || t == "uint16") return 2;
        if (t == "int" || t == "uint" || t == "float" || t == "int32" || t == "uint32" || t == "float32") return 4;
        if (t == "double" || t == "float64") return 8;
        throw std::runtime_error("PLY: unknown type " + t);
    };
    auto readVal = [](const char* b, const std::string& t) -> double {
        if (t == "float" || t == "float32") { float f; std::memcpy(&f, b, 4); return f; }
        if (t == "double" || t == "float64") { double d; std::memcpy(&d, b, 8); return d; }
        if (t == "uchar" || t == "uint8") return (unsigned char)b[0];
        if (t == "char" || t == "int8") return (signed char)b[0];
        if (t == "int" || t == "int32") { int32_t v; std::memcpy(&v, b, 4); return v; }
        if (t == "uint" || t == "uint32") { uint32_t v; std::memcpy(&v, b, 4); return v; }
        if (t == "short" || t == "int16") { int16_t v; std::memcpy(&v, b, 2); return v; }
        uint16_t v; std::memcpy(&v, b, 2); return v;
    };
    int ix = -1, iy = -1, iz = -1;
    for (size_t i = 0; i < props.size(); ++i) {
        if (props[i].name == "x") ix = int(i);
        if (props[i].name == "y") iy = int(i);
        if (props[i].name == "z") iz = int(i);
    }
    if (ix < 0 || iy < 0 || iz < 0) throw std::runtime_error("PLY: missing x/y/z");
    Cloud c(nVertex);
    if (format == "ascii") {
        for (long v = 0; v < nVertex; ++v) {
            std::vector<double> vals(props.size());
            for (auto& x : vals) in >> x;
            c[v] = {vals[ix], vals[iy], vals[iz]};
        }
    } else if (format == "binary_little_endian") {
        std::vector<int> off(props.size());
        int stride = 0;
        for (size_t i = 0; i < props.size(); ++i) { off[i] = stride; stride += size(props[i].type); }
        std::vector<char> buf(size_t(stride) * nVertex);
        in.read(buf.data(), buf.size());
        if (!in) throw std::runtime_error("PLY: truncated file");
        for (long v = 0; v < nVertex; ++v) {
            const char* b = buf.data() + size_t(v) * stride;
            c[v] = {readVal(b + off[ix], props[ix].type), readVal(b + off[iy], props[iy].type),
                    readVal(b + off[iz], props[iz].type)};
        }
    } else {
        throw std::runtime_error("PLY: unsupported format " + format);
    }
    return c;
}

// MATLAB pcread returns single-precision locations; mirror that rounding.
inline void toSingle(Cloud& c) {
    for (auto& p : c)
        for (auto& x : p) x = double(float(x));
}

// pcdownsample(cloud, 'gridAverage', step): average the points in each voxel of
// a grid anchored at the cloud's minimum corner.
inline Cloud gridAverage(const Cloud& c, double step) {
    if (c.empty()) return c;
    Vec3 mn = c[0];
    for (auto& p : c)
        for (int d = 0; d < 3; ++d) mn[d] = std::min(mn[d], p[d]);
    struct Acc { double s[3] = {0, 0, 0}; long n = 0; size_t first; };
    std::map<std::array<long, 3>, Acc> grid;
    for (size_t i = 0; i < c.size(); ++i) {
        std::array<long, 3> key;
        for (int d = 0; d < 3; ++d) key[d] = long(std::floor((c[i][d] - mn[d]) / step));
        auto it = grid.find(key);
        if (it == grid.end()) { it = grid.emplace(key, Acc{}).first; it->second.first = i; }
        for (int d = 0; d < 3; ++d) it->second.s[d] += c[i][d];
        it->second.n++;
    }
    Cloud out;
    out.reserve(grid.size());
    for (auto& kv : grid)
        out.push_back({kv.second.s[0] / kv.second.n, kv.second.s[1] / kv.second.n, kv.second.s[2] / kv.second.n});
    return out;
}

struct Mesh {
    Cloud vertices;
    std::vector<std::vector<int>> faces;  // 0-based vertex indices
    std::vector<Vec3> colors;             // one RGB (0..1) per face
};

// Splits every polygon into triangles by ear clipping in the polygon's own
// plane. Viewers such as macOS Preview fill a polygon as a triangle fan, which
// is wrong for concave outlines like the arched doorways.
inline std::vector<std::vector<int>> triangulate(const Cloud& V, const std::vector<int>& poly) {
    std::vector<int> P;
    for (int i : poly) {  // drop repeated consecutive corners
        if (!P.empty() && V[P.back()] == V[i]) continue;
        P.push_back(i);
    }
    while (P.size() > 1 && V[P.front()] == V[P.back()]) P.pop_back();
    if (P.size() < 3) return {};
    if (P.size() == 3) return {P};
    // Newell normal -> drop its dominant axis for a 2-D projection
    Vec3 n{0, 0, 0};
    for (size_t k = 0; k < P.size(); ++k) {
        const Vec3 &a = V[P[k]], &b = V[P[(k + 1) % P.size()]];
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    int drop = 0;
    for (int d = 1; d < 3; ++d) if (std::abs(n[d]) > std::abs(n[drop])) drop = d;
    int u = (drop + 1) % 3, w = (drop + 2) % 3;
    double sgn = n[drop] >= 0 ? 1.0 : -1.0;  // make the projected outline counter-clockwise
    auto X = [&](int i) { return V[i][u]; };
    auto Y = [&](int i) { return V[i][w]; };
    auto cross = [&](int a, int b, int c) { return sgn * ((X(b) - X(a)) * (Y(c) - Y(a)) - (Y(b) - Y(a)) * (X(c) - X(a))); };
    auto inside = [&](int p, int a, int b, int c) {
        return cross(a, b, p) > 0 && cross(b, c, p) > 0 && cross(c, a, p) > 0;
    };
    std::vector<std::vector<int>> out;
    std::vector<int> R = P;
    int guard = 0;
    while (R.size() > 3 && guard++ < 100000) {
        bool clipped = false;
        for (size_t k = 0; k < R.size(); ++k) {
            int a = R[(k + R.size() - 1) % R.size()], b = R[k], c = R[(k + 1) % R.size()];
            if (cross(a, b, c) <= 1e-12) continue;  // reflex or degenerate corner
            bool ear = true;
            for (int q : R)
                if (q != a && q != b && q != c && inside(q, a, b, c)) { ear = false; break; }
            if (!ear) continue;
            out.push_back({a, b, c});
            R.erase(R.begin() + k);
            clipped = true;
            break;
        }
        if (!clipped) {  // collinear leftovers: remove a flat corner, or give up with a fan
            bool removed = false;
            for (size_t k = 0; k < R.size() && !removed; ++k) {
                int a = R[(k + R.size() - 1) % R.size()], b = R[k], c = R[(k + 1) % R.size()];
                if (std::abs(cross(a, b, c)) <= 1e-12) { R.erase(R.begin() + k); removed = true; }
            }
            if (!removed) {
                for (size_t k = 1; k + 1 < R.size(); ++k) out.push_back({R[0], R[k], R[k + 1]});
                return out;
            }
        }
    }
    if (R.size() == 3 && std::abs(cross(R[0], R[1], R[2])) > 1e-12) out.push_back(R);
    return out;
}

inline void writePly(const std::string& path, const Cloud& pts, const Vec3& rgb = {0.8, 0.1, 0.1},
                     const Mesh* mesh = nullptr) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    size_t nv = pts.size() + (mesh ? mesh->vertices.size() : 0);
    out << "ply\nformat ascii 1.0\ncomment written by pmf-cpp\n";
    out << "element vertex " << nv << "\nproperty float x\nproperty float y\nproperty float z\n";
    out << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
    size_t nTri = 0;
    if (mesh)
        for (auto& f : mesh->faces) nTri += 2 * triangulate(mesh->vertices, f).size();
    if (mesh && nTri)
        out << "element face " << nTri
            << "\nproperty list uchar int vertex_indices\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n";
    std::vector<std::vector<int>> faces;
    std::vector<Vec3> fcol;
    if (mesh)
        for (size_t f = 0; f < mesh->faces.size(); ++f)
            for (auto& t : triangulate(mesh->vertices, mesh->faces[f])) {
                // Double-sided: the grammar's faces are not consistently wound (mirrored
                // facades, arch outlines), and viewers hide faces seen from behind.
                const Vec3 col = f < mesh->colors.size() ? mesh->colors[f] : Vec3{0.7, 0.7, 0.7};
                faces.push_back(t);
                fcol.push_back(col);
                faces.push_back({t[0], t[2], t[1]});
                fcol.push_back(col);
            }
    out << "end_header\n";
    auto c8 = [](double v) { return int(std::lround(std::clamp(v, 0.0, 1.0) * 255)); };
    out.precision(7);
    for (auto& p : pts) out << p[0] << ' ' << p[1] << ' ' << p[2] << ' ' << c8(rgb[0]) << ' ' << c8(rgb[1]) << ' ' << c8(rgb[2]) << '\n';
    if (mesh) {
        for (auto& p : mesh->vertices) out << p[0] << ' ' << p[1] << ' ' << p[2] << " 200 200 200\n";
        for (size_t f = 0; f < faces.size(); ++f) {
            out << faces[f].size();
            for (int i : faces[f]) out << ' ' << (i + pts.size());
            const Vec3& col = fcol[f];
            out << ' ' << c8(col[0]) << ' ' << c8(col[1]) << ' ' << c8(col[2]) << '\n';
        }
    }
}

}  // namespace pmf
