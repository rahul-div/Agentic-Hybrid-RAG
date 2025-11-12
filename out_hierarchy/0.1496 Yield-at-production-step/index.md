## 0.1496 Yield at production step

A multi-step production method can have material losses in its production process. Yield at a production step defines the successful outcome at each step.

To define a multi-step production method with yields, set ProductionStep:BaseYield for each step. It can range from 0 to 1, with 1 indicating 100% yield. A null value (blank) is also considered as 1. For a production step with BaseYield &gt;1 or &lt;= 0, the solver considers the yield as 1 and generates the following exception:

With the defined yields on each step, the maximum daily production is calculated as follows:

Maximum Daily Production= ResCap*ProdRate*(Yield on Step1)*(Yield on Step2)*…..(Yield on Stepn) where, n indicates the total number of steps in the production method.

Note : In case of parallel dependent resources, the yield of the lowest ProductionStep:StepNum is considered for the production step.

