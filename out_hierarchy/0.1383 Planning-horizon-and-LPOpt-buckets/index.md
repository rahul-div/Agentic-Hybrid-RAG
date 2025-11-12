## 0.1383 Planning horizon and LPOpt buckets

To generate a plan using the LPOpt solver, the planning horizon is broken into discrete time periods called buckets. Each bucket is a multiple of a day. For LPOpt, a day is an indivisible unit of time. The buckets can be of different lengths. For example, you can define daily buckets for the initial part of the planning horizon, weekly buckets for the latter part, and monthly buckets for the ending part.

