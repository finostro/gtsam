/* ----------------------------------------------------------------------------

 * GTSAM Copyright 2010, Georgia Tech Research Corporation,
 * Atlanta, Georgia 30332-0415
 * All Rights Reserved
 * Authors: Frank Dellaert, et al. (see THANKS for the full author list)

 * See LICENSE for the license information

 * -------------------------------------------------------------------------- */

/**
 * @file    testISAM2Persistent.cpp
 * @brief   Unit tests for persistent / copy-on-write BayesTree sharing in ISAM2
 */

#include <CppUnitLite/TestHarness.h>

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace gtsam;

namespace {

std::unordered_set<const ISAM2Clique*> collectCliquePtrs(const ISAM2& isam) {
  std::unordered_set<const ISAM2Clique*> ptrs;
  std::vector<ISAM2::sharedClique> stack(isam.roots().begin(),
                                         isam.roots().end());
  while (!stack.empty()) {
    auto c = stack.back();
    stack.pop_back();
    if (!c) continue;
    ptrs.insert(c.get());
    for (const auto& ch : c->children) {
      stack.push_back(ch);
    }
  }
  return ptrs;
}

double manualLogDetH(const ISAM2& isam) {
  double logDetR = 0.0;
  std::vector<ISAM2::sharedClique> stack(isam.roots().begin(),
                                         isam.roots().end());
  while (!stack.empty()) {
    auto c = stack.back();
    stack.pop_back();
    if (!c) continue;
    logDetR += c->conditional()->logDeterminant();
    for (const auto& ch : c->children) {
      stack.push_back(ch);
    }
  }
  return 2.0 * logDetR;
}

ISAM2Params makeParams(bool persistent) {
  ISAM2Params params;
  params.relinearizeThreshold = 0.02;
  params.relinearizeSkip = 1;
  params.cacheLinearizedFactors = true;
  params.findUnusedFactorSlots = true;
  params.factorization = ISAM2Params::CHOLESKY;
  params.persistentBayesTree = persistent;
  return params;
}

// Build a chain of N Pose3 nodes with prior on 0 and sequential BetweenFactors.
void buildPoseChain(ISAM2& isam, int nPoses, FactorIndices* odomIndices = nullptr) {
  auto priorNoise = noiseModel::Diagonal::Sigmas(
      (Vector(6) << 0.01, 0.01, 0.01, 0.01, 0.01, 0.01).finished());
  auto odomNoise = noiseModel::Diagonal::Sigmas(
      (Vector(6) << 0.05, 0.05, 0.05, 0.1, 0.1, 0.1).finished());

  for (int k = 0; k < nPoses; ++k) {
    NonlinearFactorGraph fg;
    Values vals;
    Pose3 p(Rot3::Rz(0.02 * k), Point3(1.0 * k, 0.1 * std::sin(0.3 * k), 0.0));
    vals.insert(k, p);
    if (k == 0) {
      fg.addPrior(0, p, priorNoise);
    } else {
      Pose3 delta(Rot3::Rz(0.02), Point3(1.0, 0.0, 0.0));
      fg.emplace_shared<BetweenFactor<Pose3>>(k - 1, k, delta, odomNoise);
    }
    auto res = isam.update(fg, vals);
    if (odomIndices && k > 0 && !res.newFactorsIndices.empty()) {
      odomIndices->push_back(res.newFactorsIndices[0]);
    }
  }
}

}  // namespace

/* ************************************************************************* */
TEST(testISAM2Persistent, ExactEquivalenceAndSharing) {
  const int N = 30;
  ISAM2 stock(makeParams(false));
  ISAM2 persistent(makeParams(true));

  FactorIndices stockOdom, persOdom;
  buildPoseChain(stock, N, &stockOdom);
  buildPoseChain(persistent, N, &persOdom);

  const Values parentEstBefore = persistent.calculateBestEstimate();
  const double parentLogDetBefore = persistent.logDeterminant();
  const double parentErrBefore =
      persistent.getFactorsUnsafe().error(parentEstBefore);

  EXPECT(assert_equal(stock.calculateBestEstimate(), parentEstBefore, 1e-8));
  EXPECT_DOUBLES_EQUAL(manualLogDetH(persistent), parentLogDetBefore, 1e-8);
  EXPECT_DOUBLES_EQUAL(manualLogDetH(stock), parentLogDetBefore, 1e-8);

  const auto parentPtrs = collectCliquePtrs(persistent);
  EXPECT(parentPtrs.size() >= 10);

  auto odomNoise = noiseModel::Diagonal::Sigmas(
      (Vector(6) << 0.05, 0.05, 0.05, 0.1, 0.1, 0.1).finished());

  // Fork into 4 divergent children (adding new poses + removing/replacing last odom)
  std::vector<std::shared_ptr<ISAM2>> persChildren;
  std::vector<std::shared_ptr<ISAM2>> stockChildren;
  for (int b = 0; b < 4; ++b) {
    auto pc = persistent.fork();
    auto sc = std::make_shared<ISAM2>(stock);

    NonlinearFactorGraph fg;
    Values vals;
    Pose3 pNew(Rot3::Rz(0.02 * N + 0.01 * b), Point3(1.0 * N, 0.2 * b, 0.0));
    vals.insert(N, pNew);
    Pose3 dMod(Rot3::Rz(0.02 + 0.005 * b), Point3(1.0 + 0.05 * b, 0.05 * b, 0.0));
    fg.emplace_shared<BetweenFactor<Pose3>>(N - 2, N - 1, dMod, odomNoise);
    fg.emplace_shared<BetweenFactor<Pose3>>(N - 1, N, Pose3(Rot3(), Point3(1.0, 0.0, 0.0)), odomNoise);

    // Replace the last odometry edge (N-2 -> N-1)
    FactorIndices remP{persOdom.back()};
    FactorIndices remS{stockOdom.back()};

    pc->update(fg, vals, remP);
    sc->update(fg, vals, remS);

    const Values estP = pc->calculateBestEstimate();
    const Values estS = sc->calculateBestEstimate();
    EXPECT(assert_equal(estS, estP, 1e-8));
    EXPECT_DOUBLES_EQUAL(sc->getFactorsUnsafe().error(estS),
                         pc->getFactorsUnsafe().error(estP), 1e-8);
    EXPECT_DOUBLES_EQUAL(manualLogDetH(*pc), pc->logDeterminant(), 1e-8);
    EXPECT_DOUBLES_EQUAL(manualLogDetH(*sc), pc->logDeterminant(), 1e-8);

    // Verify untouched historical cliques are physically shared with parent
    const auto childPtrs = collectCliquePtrs(*pc);
    size_t sharedCount = 0;
    for (const auto* ptr : childPtrs) {
      if (parentPtrs.count(ptr)) ++sharedCount;
    }
    EXPECT(sharedCount > 0);
    EXPECT(sharedCount < childPtrs.size());

    // Second-generation fork from child
    auto pc2 = pc->fork();
    auto sc2 = std::make_shared<ISAM2>(*sc);
    NonlinearFactorGraph fg2;
    Values vals2;
    vals2.insert(N + 1, Pose3(Rot3(), Point3(1.0 * (N + 1), 0.1 * b, 0.0)));
    fg2.emplace_shared<BetweenFactor<Pose3>>(
        N, N + 1, Pose3(Rot3(), Point3(1.0, -0.02 * b, 0.0)), odomNoise);
    pc2->update(fg2, vals2);
    sc2->update(fg2, vals2);
    EXPECT(assert_equal(sc2->calculateBestEstimate(),
                        pc2->calculateBestEstimate(), 1e-8));
    EXPECT_DOUBLES_EQUAL(manualLogDetH(*pc2), pc2->logDeterminant(), 1e-8);

    persChildren.push_back(std::move(pc));
    stockChildren.push_back(std::move(sc));
  }

  // Destroy all children and verify parent was completely unaffected
  persChildren.clear();
  stockChildren.clear();
  const Values parentEstAfter = persistent.calculateBestEstimate();
  EXPECT(assert_equal(parentEstBefore, parentEstAfter, 1e-12));
  EXPECT_DOUBLES_EQUAL(parentLogDetBefore, persistent.logDeterminant(), 1e-12);
  EXPECT_DOUBLES_EQUAL(parentErrBefore,
                       persistent.getFactorsUnsafe().error(parentEstAfter), 1e-12);
}

/* ************************************************************************* */
TEST(testISAM2Persistent, WindowOrderingMaximizesSharing) {
  const int N = 40;
  const int activeStart = 35;
  ISAM2 persistent(makeParams(true));
  auto priorNoise = noiseModel::Diagonal::Sigmas(Vector6::Constant(0.01));
  auto odomNoise = noiseModel::Diagonal::Sigmas(Vector6::Constant(0.1));

  // Build with window-aware constrained ordering: historical poses=1, active=2
  for (int k = 0; k < N; ++k) {
    NonlinearFactorGraph fg;
    Values vals;
    Pose3 p(Rot3(), Point3(1.0 * k, 0.0, 0.0));
    vals.insert(k, p);
    if (k == 0) {
      fg.addPrior(0, p, priorNoise);
    } else {
      fg.emplace_shared<BetweenFactor<Pose3>>(
          k - 1, k, Pose3(Rot3(), Point3(1.0, 0.0, 0.0)), odomNoise);
    }
    FastMap<Key, int> groups;
    for (int j = 0; j <= k; ++j) groups[j] = (j >= activeStart) ? 2 : 1;
    persistent.update(fg, vals, FactorIndices(), groups);
  }
  persistent.calculateBestEstimate();

  const auto parentPtrs = collectCliquePtrs(persistent);
  auto child = persistent.fork();
  NonlinearFactorGraph fg;
  Values vals;
  vals.insert(N, Pose3(Rot3(), Point3(1.0 * N, 0.05, 0.0)));
  fg.emplace_shared<BetweenFactor<Pose3>>(
      N - 1, N, Pose3(Rot3(), Point3(1.0, 0.05, 0.0)), odomNoise);
  FastMap<Key, int> groups;
  for (int j = 0; j <= N; ++j) groups[j] = (j >= activeStart) ? 2 : 1;
  child->update(fg, vals, FactorIndices(), groups);

  const auto childPtrs = collectCliquePtrs(*child);
  size_t sharedCount = 0;
  for (const auto* ptr : childPtrs) {
    if (parentPtrs.count(ptr)) ++sharedCount;
  }
  // Vast majority of historical cliques must remain shared
  EXPECT(sharedCount * 2 > parentPtrs.size());
  EXPECT_DOUBLES_EQUAL(manualLogDetH(*child), child->logDeterminant(), 1e-8);
}

/* ************************************************************************* */
TEST(testISAM2Persistent, ConcurrentForkAndUpdate) {
  const int N = 25;
  const int nThreads = 12;

  ISAM2 stock(makeParams(false));
  ISAM2 persistent(makeParams(true));
  buildPoseChain(stock, N);
  buildPoseChain(persistent, N);
  const Values parentEstBefore = persistent.calculateBestEstimate();
  const double parentLogDetBefore = persistent.logDeterminant();

  auto odomNoise = noiseModel::Diagonal::Sigmas(
      (Vector(6) << 0.05, 0.05, 0.05, 0.1, 0.1, 0.1).finished());

  // Compute sequential reference estimates for each thread's divergent branch
  std::vector<Values> refEst(nThreads);
  std::vector<double> refLogDet(nThreads);
  for (int t = 0; t < nThreads; ++t) {
    ISAM2 ref(stock);
    for (int step = 0; step < 3; ++step) {
      int k = N + step;
      NonlinearFactorGraph fg;
      Values vals;
      vals.insert(k, Pose3(Rot3::Rz(0.01 * t), Point3(1.0 * k, 0.05 * t, 0.0)));
      fg.emplace_shared<BetweenFactor<Pose3>>(
          k - 1, k,
          Pose3(Rot3::Rz(0.01 * (t % 3)), Point3(1.0 + 0.02 * t, 0.01 * step, 0.0)),
          odomNoise);
      ref.update(fg, vals);
    }
    refEst[t] = ref.calculateBestEstimate();
    refLogDet[t] = manualLogDetH(ref);
  }

  // Run all 12 branches concurrently from the same persistent parent snapshot
  std::vector<Values> concEst(nThreads);
  std::vector<double> concLogDet(nThreads, 0.0);
  std::vector<size_t> sharedCounts(nThreads, 0);
  const auto parentPtrs = collectCliquePtrs(persistent);

  std::vector<std::thread> threads;
  threads.reserve(nThreads);
  for (int t = 0; t < nThreads; ++t) {
    threads.emplace_back([&, t]() {
      auto branch = persistent.fork();
      for (int step = 0; step < 3; ++step) {
        int k = N + step;
        NonlinearFactorGraph fg;
        Values vals;
        vals.insert(k, Pose3(Rot3::Rz(0.01 * t), Point3(1.0 * k, 0.05 * t, 0.0)));
        fg.emplace_shared<BetweenFactor<Pose3>>(
            k - 1, k,
            Pose3(Rot3::Rz(0.01 * (t % 3)), Point3(1.0 + 0.02 * t, 0.01 * step, 0.0)),
            odomNoise);
        branch->update(fg, vals);
      }
      concEst[t] = branch->calculateBestEstimate();
      concLogDet[t] = branch->logDeterminant();
      // Nested fork inside thread
      auto leaf = branch->fork();
      (void)leaf->logDeterminant();
      auto cPtrs = collectCliquePtrs(*branch);
      size_t sc = 0;
      for (const auto* ptr : cPtrs) {
        if (parentPtrs.count(ptr)) ++sc;
      }
      sharedCounts[t] = sc;
    });
  }
  for (auto& th : threads) th.join();

  for (int t = 0; t < nThreads; ++t) {
    EXPECT(assert_equal(refEst[t], concEst[t], 1e-8));
    EXPECT_DOUBLES_EQUAL(refLogDet[t], concLogDet[t], 1e-8);
    EXPECT(sharedCounts[t] > 0);
  }
  EXPECT(assert_equal(parentEstBefore, persistent.calculateBestEstimate(), 1e-12));
  EXPECT_DOUBLES_EQUAL(parentLogDetBefore, persistent.logDeterminant(), 1e-12);
}

/* ************************************************************************* */
TEST(testISAM2Persistent, DotExportAndMarginalGuard) {
  ISAM2 persistent(makeParams(true));
  buildPoseChain(persistent, 12);
  auto child = persistent.fork();
  NonlinearFactorGraph fg;
  Values vals;
  auto odomNoise = noiseModel::Diagonal::Sigmas(Vector6::Constant(0.1));
  vals.insert(12, Pose3(Rot3(), Point3(12.0, 0.0, 0.0)));
  fg.emplace_shared<BetweenFactor<Pose3>>(
      11, 12, Pose3(Rot3(), Point3(1.0, 0.0, 0.0)), odomNoise);
  child->update(fg, vals);

  const std::string dotStr = child->dot();
  EXPECT(dotStr.find("digraph G{") != std::string::npos);
  // Count edges: should equal size() - roots().size()
  size_t edgeCount = 0;
  size_t pos = 0;
  while ((pos = dotStr.find("->", pos)) != std::string::npos) {
    ++edgeCount;
    pos += 2;
  }
  EXPECT_LONGS_EQUAL(child->size() - child->roots().size(), edgeCount);

  bool threw = false;
  try {
    (void)child->marginalCovariance(0);
  } catch (const std::logic_error&) {
    threw = true;
  }
  EXPECT(threw);
}

/* ************************************************************************* */
int main() {
  TestResult tr;
  return TestRegistry::runAllTests(tr);
}
