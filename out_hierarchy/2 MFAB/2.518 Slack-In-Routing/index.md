## 2.518 Slack In Routing

The option value controls the planning behavior of LP for routing operations with slack (holidays) between the production steps. You can select one of the following option values:

- l False : Implies a strict zero slack routing. Sub-operations (production steps) of a routing cannot start on a holiday.
- l True : Sub-operations (production steps) except the first production step can start on a holiday.

Default:

True

