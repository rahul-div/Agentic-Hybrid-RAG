## 0.1095 Deep Tree

Does not support modeling WIP through the SchedRcptsDetail table. WIP is modeled using the LastCompletedStep details in the SchedRcpts table.

MAP and LPOpt

Support the feature.

SPARQ

Supports same as the other ESP solvers with the following exception.

StepStartDate and StepEndDate are not considered in SPARQ but these are evaluated based on the Step Lead Times and the End Date of the Scheduled Receipt. The start date for every step is capped by the Start Date of the Scheduled Receipt.

