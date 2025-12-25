#!/usr/bin/env python3
import argparse
import gtsam
import time
from gtsam.symbol_shorthand import X


def main():
    parser = argparse.ArgumentParser(
        description="Optimize a .g2o pose graph using GTSAM."
    )
    parser.add_argument("input", help="Input .g2o file")
    parser.add_argument("-o", "--output", required=True, help="Output .g2o file")
    parser.add_argument(
        "-i",
        "--iterations",
        type=int,
        default=25,
        help="Number of optimizer iterations",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()

    print(f"Loading graph from {args.input} ...")
    graph, initial = gtsam.readG2o(args.input, is3D=True)

    # Fix gauge freedom (anchor first pose)
    prior_noise = gtsam.noiseModel.Diagonal.Sigmas([1e-6] * 6)
    first_key = list(initial.keys())[0]
    graph.add(
        gtsam.PriorFactorPose3(first_key, initial.atPose3(first_key), prior_noise)
    )

    if args.verbose:
        print(f"Graph has {graph.size()} factors and {len(initial.keys())} poses.")
        print(f"Running optimizer for {args.iterations} iterations...")

    # Levenberg-Marquardt optimizer
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(20)
    params.setlambdaFactor(10)
    params.setUseFixedLambdaFactor(True)
    if args.verbose:
        params.setVerbosityLM("SUMMARY")

    optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial, params)
    start_time = time.time()
    result = optimizer.optimize()
    print("--- %s seconds ---" % (time.time() - start_time))

    print(f"Writing optimized graph to {args.output}")
    gtsam.writeG2o(graph, result, args.output)

    if args.verbose:
        print("Optimization finished successfully.")


if __name__ == "__main__":
    main()
