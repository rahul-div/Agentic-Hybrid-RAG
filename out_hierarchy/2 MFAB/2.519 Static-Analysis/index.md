## 2.519 Static Analysis

The option value specifies the mode of static analysis to be performed. In static analysis only the structure of supply is analyzed, to determine the number of sub-problems into which it can be partitioned. You can enter one of the following option values:

- l 0 : Static analysis is not performed.
- l 1 : Generates the subchains.log file, which contains information on all sub-chains that are possible in the supply chain model.
- l 2 : Generates the subchains.log file and the subproblems.out file; the subproblems.out contains a list of all sub-problems that can be run in isolation. This is useful for debugging and partitioning.

