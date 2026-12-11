#!/usr/bin/env bash
set -e

grep -q "spark-master" /etc/hosts || echo "172.29.0.10 spark-master" >> /etc/hosts
grep -q "spark-worker1" /etc/hosts || echo "172.29.0.11 spark-worker1" >> /etc/hosts
grep -q "spark-worker2" /etc/hosts || echo "172.29.0.12 spark-worker2" >> /etc/hosts

/usr/sbin/sshd

exec sleep infinity
