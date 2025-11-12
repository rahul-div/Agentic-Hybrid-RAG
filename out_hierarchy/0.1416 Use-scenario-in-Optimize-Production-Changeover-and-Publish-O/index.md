## 0.1416 Use scenario in Optimize Production Changeover and Publish Optimal Production Changeover process

The Optimize Production Changeover and Publish Optimal Production Changeover processes are typically run in scenario mode to avoid changing the production environment (Live mode) data and later published to the production environment.

1. Create a new scenario using the existing Live Enterprise Supply Planning scenario.
2. Run the Publish Optimal Production Changeover process on the new scenario in the Delete mode to remove the production family constraints.
3. Run the Calculate Master Plan process on the new scenario (this is to run without the production family constraints).
4. Run the Optimize Production Changeover process on the new scenario and review the output and adjust the parameters until you have the result.
5. Run the Publish Optimal Production Changeover process on the new scenario.
6. Run the Calculate Master Plan process with the same scenario and review the results.
7. If you have the required results, run the Publish Optimal Production Changeover process in Live mode.

Note : These steps are not mandatory for running the Optimize Production Changeover and Publish Optimal Production Changeover process.

