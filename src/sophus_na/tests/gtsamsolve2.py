import gtsam

# 1. Read the .g2o file to create a factor graph and initial values
# Note: You'll need to make sure the data/MIT.g2o file is accessible from where you run this script.
graph, initial_values = gtsam.readG2o("../io/data/intel.g2o")

# 2. Add a robust kernel to handle outliers and improve performance
# A robust kernel downweights the influence of factors with large errors,
# making the optimization less sensitive to noisy or incorrect measurements.
# The Huber kernel is a common choice.
robust_graph = gtsam.NonlinearFactorGraph()
huber_kernel = gtsam.noiseModel_Robust.Create(
    gtsam.noiseModel.Isotropic.Sigmas(gtsam.Pose2(0, 0, 0).dim(), 0.1),
    gtsam.noiseModel_mEstimator_Huber.Create(1.345),
)

# Iterate through the original graph and add factors to the new robust graph
for factor in graph:
    # We are applying the robust kernel only to BetweenFactors (odometry constraints)
    # as these are most likely to contain large errors.
    if isinstance(factor, gtsam.BetweenFactorPose2):
        robust_graph.add(gtsam.RobustBetweenFactorPose2(factor, huber_kernel))
    else:
        # Other factors (e.g., priors) are added without a kernel
        robust_graph.add(factor)

# 3. Choose an optimization algorithm (e.g., Levenberg-Marquardt)
params = gtsam.LevenbergMarquardtParams()
optimizer = gtsam.LevenbergMarquardtOptimizer(robust_graph, initial_values, params)

# 4. Calculate and print the chi-squared error of the initial values
# Note that the error calculation is still performed on the original graph for a fair comparison.
initial_chi_squared_error = graph.error(initial_values)
print(f"Chi-squared error of the initial graph: {initial_chi_squared_error}")

# 5. Optimize the graph
print("\nStarting optimization with Huber kernel...")
for i in range(5):
    print(i)
    result = optimizer.optimize()
print("Optimization finished.")

# 6. Calculate and print the chi-squared error of the optimized result
chi_squared_error = graph.error(result)
print(f"Chi-squared error of the optimized graph: {chi_squared_error}")

# 7. Save the optimized graph and values to a new .g2o file
output_file = "../io/data/intel_h.g2o"
gtsam.writeG2o(robust_graph, result, output_file)
print(f"\nOptimized graph and values saved to: {output_file}")

# Optional: Print the optimized values
# print("\nOptimized values:")
# result.print_()
