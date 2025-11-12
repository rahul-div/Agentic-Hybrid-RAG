## 2.118 Create instances

In an enterprise, different supply chain plans are necessary for different business purposes. An instance is a logical partition of the supply chain, such that the inputs are segmented and the output generated is specific to a business purpose. You can use instances to perform the following:

- l Generate supply chain plans for the different stake holders dealing with distribution, manufacturing, procurement, factory planning, sales and operations planning, and so on.
- l Generate supply chain plans at various levels of details. For example, at the level of critical components and resources, at a detailed level for all components and machines, at the level of aggregated capacity and material utilization, and so on.
- l Generate supply chain plans at different frequencies, such as hourly, daily, weekly, monthly, or annual.
- l Generate supply chain plans for different purposes such as profit and cost optimization using the LPOpt solver for sourcing decisions, order by order planning using the MAP solver for daily planning, and so on.
- l Generate supply chain plans using different algorithms.
- l Generate plans using different parameters. For example, generate a plan using two different instances, with different values for the cycle time.

You can use instances to partition the supply chain in any combination of the following:

- l Horizontal: For example, you can partition the supply chain based on the business units.
- l Vertical: For example, you can partition the supply chain to generate manufacturing or distribution specific supply chain plans.
- l Application specific: For example, you can partition the supply chain such that ESP plans raw material and finished goods, and another application plans raw materials, intermediate goods, and finished goods.

