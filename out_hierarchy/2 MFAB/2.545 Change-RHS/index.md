## 2.545 Change RHS

If the value is True, in the solution returned by CPLEX, the RHS of each row where the LHS is not equal to the RHS is modified. If the value is not modified, the small round-off mismatches can result in infeasibilities after variable fixing, after a few objective levels are solved.

Default: True

The option can at times makes the RHS very small (&lt; 10e-10) and that can cause infeasibilities or performance problems. In such cases, set the option to False or set Change RHS Tolerance to 10, 9, or a smaller number.

