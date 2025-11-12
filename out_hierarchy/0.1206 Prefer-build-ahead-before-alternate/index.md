## 0.1206 Prefer build ahead before alternate

For all alternates (production method, sourcing method, purchase method, BOM components, and Resources), if there is no capacity available just in time (JIT) in the primary path and if the Prefer build ahead before alternate check box is selected in the Generate Master Plan (MAP) process page, MAP tries to generate supply by build ahead on the primary. If the Prefer build ahead before alternate check box is not selected, before build ahead MAP uses the alternate supply methods to verify if supply can be created JIT.

Note : This feature does not stop the supply generation using alternates but decides the sequence in which the MAP solver must try to generate supplies.

Deep Tree

Does not support the feature.

MAP

Supports the feature.

LPOpt

This behavior is enabled by an appropriate choice of objectives. For example, as long as the alternate objectives have a higher priority than the just-in-time planning objectives, the solver pre-builds on the primary rather than planning on the alternate path. If the just-in-time objectives have a higher priority than the alternate objectives, the solver plans using the alternate path as well, than preferring pre-build on the primary path.

SPARQ

In SPARQ, there is no option to switch to Prefer Alternate before Build Ahead. In the SPARQ algorithm, demand will be planned first by building ahead on the primary and only after the build ahead limit is reached, the ask will be made on an alternate resource or alternate supply method.

