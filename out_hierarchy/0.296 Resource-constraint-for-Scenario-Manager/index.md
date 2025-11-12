## 0.296 Resource constraint for Scenario Manager

The scenario loading from scenario manger have RespectResConstraint property in SRE\_NODE\_CONFIG\_ PROPS for service scpoweb.simulation to honor resource constraint while loading a scenario.

- l The default value of the RespectResConstraint property is 0. In this case, search SKUS of the search defined in the scenario are connected with related SKUs.
- l When RespectResConstraint property is set to 1, it respects the CheckMaxCap of the resource.
- o The related SKUs of a resource are only considered when Res: CheckMaxCap of the resource is either Hard or Flexible.
- o The related SKUs of a resource are not considered when Res: CheckMaxCap of the resource is either Soft or Off.

