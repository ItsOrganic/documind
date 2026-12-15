# Larkspur Cloud Operations Handbook

This handbook describes how the Larkspur Cloud platform team runs production. It is a fictional document written for testing DocuMind.

## Service Levels

### Availability

The public API has a monthly availability target of 99.95 percent. The internal admin console has a lower target of 99.5 percent because it is only used by staff.

Availability is measured by synthetic probes that call the health endpoint every 30 seconds from three regions. A minute counts as unavailable when at least two of the three regions see a failed probe.

### Service Credits

If monthly availability falls below 99.95 percent, customers on the Business plan receive a service credit of 10 percent of their monthly bill. Below 99.0 percent the credit rises to 25 percent.

Credits must be requested through a support ticket within 30 days of the end of the affected month. Credits are applied to the next invoice and are never paid out in cash.

## Incident Response

### Severity Levels

A SEV1 incident is a full outage of the public API or any data loss. A SEV2 incident is a partial outage or severe slowness affecting more than 5 percent of requests. A SEV3 incident is a minor problem with a workaround.

For a SEV1, the on-call engineer must acknowledge the page within 5 minutes. For a SEV2 the acknowledgement target is 15 minutes, and SEV3 issues are handled during business hours.

### Roles

Every SEV1 and SEV2 incident has an incident commander, a communications lead and at least one operations engineer. The incident commander makes decisions and does not debug. The communications lead posts a status page update at least every 30 minutes until the incident is resolved.

### Postmortems

A blameless postmortem is required for every SEV1 and SEV2 incident. The draft is due within 5 business days of resolution and is reviewed in the weekly reliability meeting on Thursdays.

## On-Call

### Rotation

The platform team runs a weekly on-call rotation that hands over every Monday at 10:00 UTC. Each rotation has a primary and a secondary engineer. If the primary does not acknowledge a page within the target time, it escalates to the secondary, and after a further 10 minutes to the engineering manager.

### Compensation

Engineers receive one day of time off for every week spent as primary on-call. Pages that wake an engineer between 22:00 and 07:00 local time are also paid at a fixed rate of 50 euros each.

## Deployments

### Release Windows

Production deployments are allowed Monday to Thursday between 09:00 and 16:00 UTC. Deployments on Fridays, weekends and public holidays need written approval from the head of engineering.

A change freeze runs from 15 December to 5 January every year. During the freeze, only fixes for SEV1 and SEV2 incidents may be deployed.

### Rollbacks

Every deployment uses a canary that receives 5 percent of traffic for 20 minutes. If the canary error rate is more than twice the baseline error rate, the deployment is rolled back automatically.

Database migrations must be backwards compatible for one release, so that a rollback of the application never needs a rollback of the schema.

## Data Retention

### Backups

Postgres databases are backed up with a full snapshot every night at 02:00 UTC and continuous write-ahead log archiving. Snapshots are kept for 35 days. Point-in-time recovery is possible to any second within the last 7 days.

Backups are restored to a staging environment every quarter to prove that they work. A restore drill that takes longer than 4 hours is treated as a SEV3 incident.

### Logs

Application logs are kept for 30 days in the hot store and 13 months in cold storage. Audit logs are kept for 7 years. Logs must never contain passwords, API keys or the contents of customer documents.

### Customer Deletion

When a customer closes their account, their data is deleted from the primary databases within 30 days. Copies in backups expire naturally when those backups are deleted, which takes at most 35 more days.

## Error Codes

The API returns errors as JSON with a machine-readable code. Support engineers should know the following codes.

### E-1001 Invalid API key

E-1001 means the API key in the Authorization header is missing, malformed or revoked. The fix is to create a new key in the console under Settings, API Keys.

### E-2040 Quota exceeded

E-2040 is returned when an organization exceeds its monthly request quota. The default quota on the Starter plan is 100,000 requests per month. The quota resets at 00:00 UTC on the first day of each month.

### E-3107 Region unavailable

E-3107 means the requested region is temporarily unavailable, usually during a regional failover. Clients should retry against the secondary region named in the X-Larkspur-Fallback-Region response header.

### E-4012 Payload too large

E-4012 is returned when a request body is larger than 10 MB. Uploads larger than 10 MB must use the multipart upload API, which accepts files up to 5 GB.

### E-5003 Upstream timeout

E-5003 means an internal dependency did not answer within 25 seconds. These errors are safe to retry with exponential backoff, starting at 1 second and doubling up to a maximum of 32 seconds.

## Security

### Access Reviews

Access to production systems is reviewed every 90 days. Any account that has not been used for 60 days is disabled automatically.

### Secrets

Secrets are stored in the Larkspur vault and rotated every 180 days, or immediately after an engineer with access leaves the company. Secrets must never be committed to Git; a pre-commit hook named secret-scan blocks commits that contain anything that looks like a key.

### Laptops

Company laptops must use full-disk encryption and lock the screen after 5 minutes of inactivity. A lost laptop must be reported to the security team within 1 hour.
