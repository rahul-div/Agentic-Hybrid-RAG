## 0.383 Add or edit a node pool

If you are an administrator, you can create and edit a node pool and associate processes with the pool. When editing a pool that is running, the changes take place without restarting the node pool manager. Generally, having additional node pools increases the availability. For example, if one node pool is unavailable to run a job, then another node pool can run the requested job.

Some continuous jobs must be assigned to specific users through a role, because each node is assigned to a specific user when the job is invoked. These jobs are visible when you click the User persistence tab when adding a node pool.

