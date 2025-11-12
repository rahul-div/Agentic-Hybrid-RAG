## 0.1119 Define independent demand data

Independent demand data, a primary input to ESP, consists of customer orders and forecast orders. A customer order is the actual demand that is input to ESP and forecast is the continuous demand that can originate from the Demand application or any forecasting system.

The process to set up independent demand data also includes calculating the priority and sequence of each order. When ESP generates a plan, the sequence in which the demand orders are processed is based on the settings in the Calculate Master Plan, Generate Master Plan (MAP), or Generate Master Plan (LpOpt) process pages. The priorities defined manually for the demands are considered only if the settings in the process pages facilitate it.

