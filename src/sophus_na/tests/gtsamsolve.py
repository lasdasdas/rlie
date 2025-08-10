import gtsam

# 1. Read the .g2o file to create a factor graph and initial values
# Note: You'll need to make sure the data/MIT.g2o file is accessible from where you run this script.
graph, initial_values = gtsam.readG2o("../io/data/intel.g2o")

# 2. Choose an optimization algorithm (e.g., Levenberg-Marquardt)
params = gtsam.LevenbergMarquardtParams()
optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_values, params)

# 3. Calculate and print the chi-squared error of the initial values
initial_chi_squared_error = graph.error(initial_values)
print(f"Chi-squared error of the initial graph: {initial_chi_squared_error}")

# 4. Optimize the graph
print("\nStarting optimization...")
for i in range(40):
    print(i)
    result = optimizer.optimize()
print("Optimization finished.")

# 5. Calculate and print the chi-squared error of the optimized result
# The graph.error() method computes the total chi-squared error for the given set of values.
chi_squared_error = graph.error(result)
print(f"Chi-squared error of the optimized graph: {chi_squared_error}")

output_file = "../io/data/intel_o.g2o"
gtsam.writeG2o(graph, result, output_file)

# Optional: Print the optimized values
# print("\nOptimized values:")
# result.print_()
