## 2.1341 Exception management

Exceptions indicate blocking constraints in the supply chain. The algorithm selects alternate supplying options to meet the demands in order to work around these constraints. In some instances, the demand cannot be completely met or met late or early due to these constraints.

Plan exceptions can be of two types: detailed and aggregated. The Calculate Master Plan process generates detailed exceptions based on demand order. Aggregate capacity and material exceptions represent the overall shortage of capacity and materials to meet all the demands. The generation of exceptions is controlled by the Exception Aggregation option on the Calculate Master Plan process page.

Depending on the type of exceptions that are generated, the Calculate Master Plan process updates the following tables:

- l SKU exceptions: SKUException
- l Resource exceptions: ResException
- l Links between independent demands and exceptions generated:ExceptionOrderRelation

