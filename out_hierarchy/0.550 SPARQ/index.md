## 0.550 SPARQ

Supports the use of date effective BOM components but with some limitations. The limitations are explained in the following example.

Example

: Consider a scenario where the records in the BOM table are as follows:

- l

- FG &gt; RM1: 1/1/19 to 2/1/19

- l

- FG &gt; RM2: 1/1/19 to 2/1/19

- l

- FG &gt; RM3: 2/1/19 to 3/1/19

- l

- FG &gt; RM4: 2/1/19 to 3/1/19

- l

- FG &gt; RM5: 3/1/19 to 4/1/19

- l

- FG &gt; RM6: 1/1/19 to 4/1/19

| JIT ask date for FG   | Availability of RM   | Availability of RM                   |
|-----------------------|----------------------|--------------------------------------|
| 1/15/19               | AllRM                | RM1 + RM2 + RM6 > FG promised on JIT |
| 2/15/19               | AllRM                | RM3 + RM4 + RM6 > FG promised on JIT |
| 3/15/19               | AllRM                | RM5 + RM6 > FG promised on JIT       |

| JIT ask date for FG   | Availability of RM   | Availability of RM                                                                                                                                                                                     |
|-----------------------|----------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 2/15/19               | All RMexcept RM3     | Build Ahead is not supported in SPARQ across BOM Effectivity. Hence, although RM1 and RM2 are available, they will not be used to produce FG and demand will be short with RM3 as constraint reported. |
| 5/15/19               | AllRM                | Since there is no BOM available on JIT ask date, demand will be short with BROKENBOM constraint.                                                                                                       |

As a workaround for the above, alternate supply methods with effectivity can be used.

