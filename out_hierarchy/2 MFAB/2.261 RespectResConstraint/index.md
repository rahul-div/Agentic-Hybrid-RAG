## 2.261 RespectResConstraint

When RespectResConstraint is set to 0 , all the SKUs sharing any resource (irrespective of soft or off constraint) will be grouped together to form a single batch. When RespectResConstraint is set to 1 , SKUs will only be grouped together if they share a Hard/Flexible constraint resource. The SKUs which share only soft or off resources will not be grouped into a single batch. The default value of RespectResConstraint is set to 0 .

