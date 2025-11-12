## 0.621 Define smart Infinite Capacity and Material Planning mode

A full constrained plan provides the best possible solution after considering all constraints in a supply chain. Although this is the objective of automated planning, there can be situations where knowledge of flexibility can help maneuver constraints. In the ICMP mode, certain resources and materials can be defined as flexible resources and materials. The LPOpt solver can generate a plan in the Infinite Capacity and Material Planning (ICMP) mode in which a resource is considered as having infinite capacity and a material is considered as having infinite supply. Set the Res:CheckMaxCap field value to 4 (Flexible) to define a resource as a flexible resource. The Res:ReleaseFenceDur field value specifies the duration, from the plan start date, from which the ICMP mode is active. The Start date value is specified in the Generate Master Plan (LpOpt) process page.

In the ICMP mode the solver first tries to meet demand using all available material and capacity in the supply chain; if unsuccessful the solver then overloads a high efficiency flexible resource.

Deep Tree, MAP, SPARQ Do not support ICMP.

