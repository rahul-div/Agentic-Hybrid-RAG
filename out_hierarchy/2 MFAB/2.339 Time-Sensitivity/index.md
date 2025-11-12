## 2.339 Time Sensitivity

Limits the total run time of solving all the objectives. This ensures that any LP objective can be solved within solver time limit, however only mandatory and sweeper objectives are solved after the solver time limit.

The following options are available:

- l Mandatory : Objectives that must be solved and cannot be interrupted.
- l Rollback point : Objectives that must be solved within solver time limit, but can be interrupted after this limit. If an objective in the hierarchy is interrupted, the solver is rolled back to the recently solved objective, which must be a Rollback point objective or a Mandatory objective.
- l Optional : Objectives that must be solved within solver time limit, but can be interrupted after this limit. The solver cannot be rolled back to an Optional objective.
- l Sweeper : Objectives that must be solved and cannot be interrupted. These are similar to the Mandatory objectives, except that they are placed at the end of the hierarchy.

OptObjectiveSet

Choose option set ESP\_LP\_CD\_1.2(P)

RuleSet

Define Objective Level

Save

Category:

Range:

LpMethod:|

Independent demand

More Actions v

OptObjectiveSeq

Objective:

Plan independent demand closer to target date for laye

OD

OD

Primal|

