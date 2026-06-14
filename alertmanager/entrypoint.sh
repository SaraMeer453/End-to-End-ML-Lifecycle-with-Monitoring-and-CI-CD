#!/bin/sh
# entrypoint.sh
# Substitutes SLACK_WEBHOOK_URL into the alertmanager config template
# and starts Alertmanager.

sed "s|\${SLACK_WEBHOOK_URL}|${SLACK_WEBHOOK_URL}|g" /config/alertmanager.yml.template > /etc/alertmanager/alertmanager.yml

exec /bin/alertmanager --config.file=/etc/alertmanager/alertmanager.yml
