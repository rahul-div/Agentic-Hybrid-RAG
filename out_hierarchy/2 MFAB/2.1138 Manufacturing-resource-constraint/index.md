## 2.1138 Manufacturing resource constraint

Specify one of the following options to constrain resource:

- l Hard: : Do not allow the resource to be loaded beyond its maximum capacity (CalData:Avail) in any bucket.
- l Soft: Allow the resource to be loaded beyond its maximum capacity. An exception is generated if the maximum capacity is exceeded for an individual bucket.
- l None : Allow the resource to be loaded beyond its maximum capacity. No exception is generated if the maximum capacity is exceeded for an individual bucket.

