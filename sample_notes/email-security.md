# Email security basics for small businesses

SPF, DKIM, and DMARC work together to make email spoofing harder. SPF lists the servers allowed to send mail for a domain. DKIM adds a cryptographic signature to outgoing mail. DMARC tells receiving servers what to do when SPF or DKIM checks fail, and where to send reports.

A sensible DMARC rollout starts with a monitor only policy of p=none while reports are reviewed. Once every legitimate sender passes alignment, move to p=quarantine and then to p=reject. Skipping the monitoring stage can cause real invoices and quotes to be rejected.

Bank detail changes deserve a separate human check. Any email asking for payment to a new bank account should be verified by phoning a number already on file, never a number supplied in the email itself.
