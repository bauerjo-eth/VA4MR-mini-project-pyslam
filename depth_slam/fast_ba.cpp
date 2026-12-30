// pySLAM's local bundle adjustment (optimizer_g2o.local_bundle_adjustment, pinhole) with the graph
// built here instead of one Python call per edge. Same vertices, edges, order, solver and outlier step.
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include "g2o/core/block_solver.h"
#include "g2o/core/optimization_algorithm_levenberg.h"
#include "g2o/core/robust_kernel_impl.h"
#include "g2o/core/sparse_optimizer.h"
#include "g2o/solvers/eigen/linear_solver_eigen.h"
#include "g2o/types/sba/types_six_dof_expmap.h"
namespace py = pybind11;
using Rows = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// poses: n x 12 (R row by row, t), world to camera | points: m x 3 | edges: point, pose, u, v, 1/sigma^2, u in the right image or -1
// returns poses, points, chi2 per edge, depth positive per edge
py::tuple adjust(Rows poses, const Eigen::VectorXi& pose_id, const Eigen::VectorXi& fixed, Rows points,
                 const Eigen::VectorXi& point_id, const Rows& edges, double fx, double fy, double cx, double cy, double bf, int rounds) {
    // This g2o build never frees what is added to a graph. Destroyed in reverse order: opt first, then its parts.
    std::vector<std::unique_ptr<g2o::RobustKernelHuber>> kernels;
    std::vector<std::unique_ptr<g2o::HyperGraph::HyperGraphElement>> parts;
    using Solver = g2o::BlockSolver_6_3;
    g2o::OptimizationAlgorithmLevenberg algorithm(std::make_unique<Solver>(std::make_unique<g2o::LinearSolverEigen<Solver::PoseMatrixType>>()));
    g2o::SparseOptimizer opt;
    opt.setAlgorithm(&algorithm);
    std::vector<g2o::VertexSE3Expmap*> V(poses.rows());
    std::vector<g2o::VertexSBAPointXYZ*> P(points.rows());
    std::vector<g2o::OptimizableGraph::Edge*> E(edges.rows());
    auto in_front = [](g2o::OptimizableGraph::Edge* e) {
        auto* p = static_cast<g2o::VertexSBAPointXYZ*>(e->vertices()[0]); auto* c = static_cast<g2o::VertexSE3Expmap*>(e->vertices()[1]);
        return c->estimate().map(p->estimate())(2) > 0.0;
    };
    for (int i = 0; i < poses.rows(); ++i) {
        auto* v = V[i] = new g2o::VertexSE3Expmap();
        Eigen::Matrix3d R = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(&poses(i, 0));
        v->setEstimate(g2o::SE3Quat(R, Eigen::Vector3d(poses(i, 9), poses(i, 10), poses(i, 11))));
        v->setId(pose_id[i]); v->setFixed(fixed[i]); opt.addVertex(v); parts.emplace_back(v);
    }
    int e = 0;
    for (int i = 0; i < points.rows(); ++i) {
        auto* v = P[i] = new g2o::VertexSBAPointXYZ();
        v->setId(point_id[i]); v->setEstimate(points.row(i).transpose()); v->setMarginalized(true); opt.addVertex(v);
        parts.emplace_back(v);
        for (; e < edges.rows() && int(edges(e, 0)) == i; ++e) {
            const bool stereo = edges(e, 5) >= 0;
            g2o::OptimizableGraph::Edge* k;
            if (stereo) {
                auto* s = new g2o::EdgeStereoSE3ProjectXYZ();
                s->fx = fx; s->fy = fy; s->cx = cx; s->cy = cy; s->bf = bf;
                s->setMeasurement(Eigen::Vector3d(edges(e, 2), edges(e, 3), edges(e, 5)));
                s->setInformation(Eigen::Matrix3d::Identity() * edges(e, 4)); k = s;
            } else {
                auto* m = new g2o::EdgeSE3ProjectXYZ();
                m->fx = fx; m->fy = fy; m->cx = cx; m->cy = cy;
                m->setMeasurement(Eigen::Vector2d(edges(e, 2), edges(e, 3)));
                m->setInformation(Eigen::Matrix2d::Identity() * edges(e, 4)); k = m;
            }
            kernels.push_back(std::make_unique<g2o::RobustKernelHuber>()); auto* huber = kernels.back().get(); huber->setDelta(std::sqrt(stereo ? 7.815 : 5.991)); k->setRobustKernel(huber);
            k->setVertex(0, v); k->setVertex(1, V[int(edges(e, 1))]); opt.addEdge(k); E[e] = k; parts.emplace_back(k);
        }
    }
    opt.initializeOptimization(); opt.optimize(5); opt.computeActiveErrors();
    for (size_t i = 0; i < E.size(); ++i) {
        if (E[i]->chi2() > (edges(i, 5) >= 0 ? 7.815 : 5.991) || !in_front(E[i])) E[i]->setLevel(1);
        E[i]->setRobustKernel(nullptr);
    }
    opt.initializeOptimization(); opt.optimize(rounds); opt.computeActiveErrors();
    Eigen::VectorXd chi2(edges.rows()); Eigen::VectorXi front(edges.rows());
    for (size_t i = 0; i < E.size(); ++i) { chi2[i] = E[i]->chi2(); front[i] = in_front(E[i]); }
    for (int i = 0; i < poses.rows(); ++i) {
        Eigen::Matrix3d R = V[i]->estimate().rotation().toRotationMatrix();
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) poses(i, 3 * r + c) = R(r, c);
        poses.block<1, 3>(i, 9) = V[i]->estimate().translation().transpose();
    }
    for (int i = 0; i < points.rows(); ++i) points.row(i) = P[i]->estimate().transpose();
    return py::make_tuple(poses, points, chi2, front);
}
PYBIND11_MODULE(fast_ba_native, m) { m.def("adjust", &adjust); }
