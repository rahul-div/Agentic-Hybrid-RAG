## 0.46 Configure last login information display

1. Navigate to System Properties workflow.
2. Select Shell in the properties drop-down list.
3. Set the shell.enable.lastlogin.info property to true .
4. Click Save .
5. Restart the server.

After the configuration is complete:

- l On successful login, you can view the date and timestamp of your last active session.
- l If you have an active session and you try to log into another session, a notification message is displayed. You can still proceed using the application.
- l When there is a session logout due to explicit user log out or timeout, the system stores the session state to inform the last active session details.
- l If the server is restarted, all last login information of the users are cleared, so that no logged in instance is available for any user.

For more information on concurrent login, see "Concurrent login" in the ABPP Installation Guide .

