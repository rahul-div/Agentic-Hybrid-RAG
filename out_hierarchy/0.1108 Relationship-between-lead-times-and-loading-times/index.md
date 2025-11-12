## 0.1108 Relationship between lead times and loading times

The system calculates a minimum loading time for each supply-the minimum amount of time required on each resource, based on resource capacity. If the lead time for a supply is less than its minimum resource loading time, the supply can be late and one of these exceptions can occur:

- l Cannot meet demand on time. Production method lead time is less than minimum loading time on manufacturing resource.
- l Cannot meet demand on time. Sourcing lead time is less than minimum loading time on transportation or handling resource.

The number of supply orders concurrently loaded on the same resource has no effect on these exceptions.

