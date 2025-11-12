## 2.403 Multi-sweep approach

The approach makes three sweeps of the supply chain. First, to establish the intended production profiles for all operations, then to do the actual lot-sizing that accounts for material feasibility, and finally a third sweep to eliminate any over production caused by actual infeasibilities. The options that must be set for this approach are as follows:

- l Lotsize Method: Sweep

- l Lotsize Direction: Multiple

- l Lotsize Check: Material Capacity

- l Lotsize Opplans

The initial sweep up is used to calculate the most material optimistic operation profiles based on downstream lot-sizing decisions. In this case, the sweep is actually made of the buffers in reverse supply chain order. Initially, the LP production and consumption profiles are calculated for each buffer. These profiles are used to help stay close to the LP solution, especially for buffer without any consumption, such as occurs at buffers that have material only for safety stock.

When a buffer is processed during this sweep, its current consumption profile is calculated, which automatically includes the effects of any downstream lot-sizing decisions. Demand requests are also included, but only according to the LP solution. The intended amount of production at time t is calculated as the maximum of the cumulative LP production level not covered by the cumulative current production, and the current required production. The latter is calculated as the current cumulative

production up to but not including the current bucket, minus current cumulative consumption (including this bucket) that is beyond cumulative WIP. The intended production decreases as each operation plan is lot-sized (assigned a positive value). Instead of assigning this entire requirement to the first operation plan, it is divided proportionally among the non-zero plans (though the round up of one of these may eliminate the necessity for the others).

Another consideration is how to treat operation plans that produce into the buffer before the manufacturing lead-time (MLT). MLT is the maximum time required for new material (not WIP) to reach the buffer. Plans that occur before this time are likely made possible due to the existence of WIP. It is not clear if there will be sufficient WIP to allow the plan to be rounded up. By default, plans within the MLT are rounded down. They are rounded up if the Lotsize Assume No Wip option is set to False.

At the conclusion of this sweep, the current solution for each operation is saved and will be used to direct the next sweep down in which the actual lot-sizing is done. The original values of all operation plans were previously saved and are now restored. This includes restoring the original capacity utilization, which is done as the original operation plan values are restored. Also, the current available material profiles of all buffers are removed so that they will be recalculated using the latest (lot-sized) plan.

The second sweep is a sweep down the supply chain by operation. The list of operations is sorted first by maximum level (the maximum level among all consumed buffers) and then by those operations with non-zero LP operation plans. The final criteria orders primary operations before alternates. The basic algorithm is applied to each operation using the profile calculated in the first sweep as a guide. Resource capacity and material feasibility are checked when a final value is assigned even if it is not rounded up.

The first time material feasibility is checked at a buffer, the current material availability is calculated as the sum of WIP and the current producing operation plans. Any non-zero demand satisfaction variables (planned by the LP) will be used to reduce this profile. Demand always gets first shot at the material (regardless of its priority). If the material is insufficient for one of these demand variables then that variable is reduced to the amount available. This profile is updated (reduced) when a non-zero value is assigned to a consuming operation. If the supply chain contains a cycle, that is, if the operation produces into a lower level buffer then the material availability of produced buffer also has to be updated (increased). Cycles can destroy the integrity of this process if an operation plan eventually feeds back to itself (as may happen in long buckets that are usually towards the end of the horizon).

Finally, a third sweep up is performed to remove any over production. Over production can easily occur as the intended profiles calculated in the first sweep up might have been overly optimistic. Operations early in the supply chain might have been rounded way up because they consume from infinite buffers, but this could not be feasibly done at later stages; or it may be that an operation ended up producing too late for some shortable demand. This pass can be avoided using the Lotsize Eoh Sweep option. This pass can be disabled and used only as a debugging tool. This pass, like the first pass, sweeps up the supply chain by buffer, but in this case it considers all buffers at a given stage. It calculates the current excess production profile and the LP's excess production profile for each buffer in this stage. It then examines the non-zero producing operation plan,s earliest to latest, by buffer (not by bucket). The excess at time t is calculated as the current cumulative excess at t less the LP's cumulative excess at t. If this is positive, the operation plan is reduced. Due to the operation's lot-size multiple or minimum this may not be possible. But this must be verified for all buffers consumed, any one of which might not have enough excess to allow this reduction.

If an operation plan is reduced, the excess material profile of all consumed buffers is updated. The resource capacity is not updated as operations can only be reduced. If the supply chain contains a cycle,

this procedure might produce a Negative on-hand (NOH).

