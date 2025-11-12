## 0.381 Field descriptions

- l Job ID : Unique ID for the job. A job is a process with configuration and options.
- l Process Name : Name of the job that is running. The service name is the name given to the job when it was initiated.
- l Batch Name : If the job was submitted through the batch interface, the optional name of the batch under which it was submitted. This can be used to designate different batch runs that occur at different times or for different purposes (for example, weekly, nightly). For jobs run through the user interface, this field is blank.
- l Batch Step Name : If the job was submitted through the batch interface, the optional name of the batch step under which it was submitted. This can be used to designate different steps of a batch run. For jobs run through the user interface, this field is blank.
- l User Name : User who initiated the job.

- l Requested Start Date : Date and time when the process was submitted for processing
- l Start Date : Date and time when the job began.
- l End Date : Date and time when the job was complete.
- l Last Updated Date : Date and time when the status of the job was last updated.
- l Time Elapsed/Total Processing Time : Duration for which the job is running or the time total time taken to process the job.
- l Status : Status of the job as it is processed. Error messages are displayed if problems occur during processing.
- l Percent Complete : How much of the job is completed.
- l System Exceptions : Number of system exceptions generated during job processing.
- l Application Exceptions : Number of exceptions found by an application during the processing of the job. These are usually business exceptions.
- l Result Code : Batch process return codes:
- o Normal : Indicates a successful job.
- o Error : Indicates an error occurred during processing.
- o User Terminated : Indicates that a user canceled the job before it was completed.
- l Error Code : Job error codes:
- o 0 : No error
- o 1 : Job never assigned
- o 2 : Job dropped below minimum assigned nodes requirement
- o 3 : Job initialization failed
- o 4 : Job processing failed
- o 5 : Job final processing failed
- o 6 : Job shutdown failed
- o 7 : Action Failures are ignored
- o 8 : Job did not start to predecessor failure
- l Search Name : Search used to run the process (if applicable).

