## 2.486 Exact Oplen For Opdays

If the option value is set to

, the exact operation lead time (rather than the rounded lead time) is used when the

True

Minimize operation plans after accounting for days spanned operation plans

and objectives are solved. In certain cases, setting the option value to

the previous objectives provide a more Just-in-Time (JIT) plan.

Default:

False

Fixed Cons Flow Cover

l

If the option value is set to

True

, the fixed consumers (firm plans) are considered when planning for the days of cover requirements.

If the option value is

l

False

, only fresh plans created by LPOPT are considered when planning for the days of cover requirements.

Default: False

Flow Analysis

If the option value is True , for each bucket, the flows into buffers are analyzed by eliminating certain operation and inventory variables and inventory balance constraints. The problem size is reduced and from the buffer.log file you can determine why certain operation plans or buffer inventory levels are zero.

Default:

True

