## 2.418 Lotsize Direction

The option value specifies the direction to use in the lot-size method.

- l Down : Start from upstream and move downstream.
- l Up : Start from downstream and move upstream.
- l Multiple : Valid only when Lotsize Method is set to Sweep. First, upstream sweep is performed to determine the most optimistic buffer and operation profiles. Then, downstream sweep is performed to actually lot-size using the profile as a guide. This is intended for multi-stage lotsizing.

