// Static k-d tree for nearest-neighbour distance queries
// (replaces MATLAB KDTreeSearcher + knnsearch with k=1 or k=2).
#pragma once

#include <algorithm>
#include <limits>
#include <numeric>

#include "pmf/common.hpp"

namespace pmf {

class KDTree {
public:
    KDTree() = default;
    explicit KDTree(const Cloud& pts) { build(pts); }

    void build(const Cloud& pts) {
        pts_ = pts;
        idx_.resize(pts_.size());
        std::iota(idx_.begin(), idx_.end(), 0);
        nodes_.clear();
        nodes_.reserve(pts_.size() / kLeaf * 2 + 4);
        if (!pts_.empty()) root_ = buildRec(0, int(idx_.size()));
    }

    bool empty() const { return pts_.empty(); }
    size_t size() const { return pts_.size(); }

    // Euclidean distance to the nearest data point. If `skip` >= 0, the data
    // point with that index is ignored (used for k=2 self-queries).
    double nearest(const Vec3& q, int skip = -1) const {
        double best = std::numeric_limits<double>::infinity();
        if (!pts_.empty()) search(root_, q, best, skip);
        return std::sqrt(best);
    }

private:
    static constexpr int kLeaf = 12;
    struct Node {
        int lo, hi;      // range in idx_ for leaves
        int dim;         // split dim, -1 for leaf
        double split;
        int left, right;
        Vec3 bmin, bmax;  // bounding box
    };

    int buildRec(int lo, int hi) {
        Node n{};
        n.lo = lo;
        n.hi = hi;
        n.bmin = {1e300, 1e300, 1e300};
        n.bmax = {-1e300, -1e300, -1e300};
        for (int i = lo; i < hi; ++i)
            for (int d = 0; d < 3; ++d) {
                n.bmin[d] = std::min(n.bmin[d], pts_[idx_[i]][d]);
                n.bmax[d] = std::max(n.bmax[d], pts_[idx_[i]][d]);
            }
        int id = int(nodes_.size());
        nodes_.push_back(n);
        if (hi - lo <= kLeaf) {
            nodes_[id].dim = -1;
            return id;
        }
        int dim = 0;
        double ext = -1;
        for (int d = 0; d < 3; ++d)
            if (n.bmax[d] - n.bmin[d] > ext) { ext = n.bmax[d] - n.bmin[d]; dim = d; }
        int mid = (lo + hi) / 2;
        std::nth_element(idx_.begin() + lo, idx_.begin() + mid, idx_.begin() + hi,
                         [&](int a, int b) { return pts_[a][dim] < pts_[b][dim]; });
        double split = pts_[idx_[mid]][dim];
        int l = buildRec(lo, mid);
        int r = buildRec(mid, hi);
        nodes_[id].dim = dim;
        nodes_[id].split = split;
        nodes_[id].left = l;
        nodes_[id].right = r;
        return id;
    }

    static double boxDist2(const Node& n, const Vec3& q) {
        double s = 0;
        for (int d = 0; d < 3; ++d) {
            double v = 0;
            if (q[d] < n.bmin[d]) v = n.bmin[d] - q[d];
            else if (q[d] > n.bmax[d]) v = q[d] - n.bmax[d];
            s += v * v;
        }
        return s;
    }

    void search(int id, const Vec3& q, double& best, int skip) const {
        const Node& n = nodes_[id];
        if (boxDist2(n, q) >= best) return;
        if (n.dim < 0) {
            for (int i = n.lo; i < n.hi; ++i) {
                int k = idx_[i];
                if (k == skip) continue;
                const Vec3& p = pts_[k];
                double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best) best = d2;
            }
            return;
        }
        if (q[n.dim] < n.split) {
            search(n.left, q, best, skip);
            search(n.right, q, best, skip);
        } else {
            search(n.right, q, best, skip);
            search(n.left, q, best, skip);
        }
    }

    Cloud pts_;
    std::vector<int> idx_;
    std::vector<Node> nodes_;
    int root_ = 0;
};

// MATLAB more/resolution.m: minimum nearest-neighbour spacing of a cloud.
inline double cloudResolution(const Cloud& D) {
    KDTree t(D);
    double res = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < D.size(); ++i) res = std::min(res, t.nearest(D[i], int(i)));
    return res;
}

}  // namespace pmf
