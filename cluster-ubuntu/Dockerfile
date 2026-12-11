FROM apache/spark:3.5.3 AS spark-dist

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-11-jdk-headless \
    openssh-server \
    openssh-client \
    curl \
    wget \
    iputils-ping \
    iproute2 \
    net-tools \
    procps \
    nano \
    sudo \
    python3 \
    python3-pip \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    pyspark==3.5.3 \
    numpy \
    pandas \
    matplotlib \
    jupyter \
    nbconvert \
    ipykernel

ENV JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
ENV SPARK_HOME=/opt/spark
ENV PYSPARK_PYTHON=python3
ENV PYSPARK_DRIVER_PYTHON=python3
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/jvm/java-11-openjdk-amd64/bin:/opt/spark/bin:/opt/spark/sbin

RUN ln -sf /usr/lib/jvm/java-11-openjdk-amd64/bin/jps /usr/local/bin/jps

RUN useradd -m -s /bin/bash sparkuser && \
    echo "sparkuser:spark" | chpasswd && \
    echo "sparkuser ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

COPY --from=spark-dist /opt/spark /opt/spark

RUN mkdir -p /var/run/sshd /home/sparkuser/.ssh /opt/spark/data /opt/spark/logs /opt/spark/work && \
    sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config && \
    sed -i 's/^#\?PubkeyAuthentication.*/PubkeyAuthentication yes/' /etc/ssh/sshd_config && \
    ssh-keygen -t rsa -P "" -f /home/sparkuser/.ssh/id_rsa && \
    cp /home/sparkuser/.ssh/id_rsa.pub /home/sparkuser/.ssh/authorized_keys && \
    printf "Host *\n    StrictHostKeyChecking no\n    UserKnownHostsFile /dev/null\n    LogLevel ERROR\n" > /home/sparkuser/.ssh/config && \
    chmod 700 /home/sparkuser/.ssh && \
    chmod 600 /home/sparkuser/.ssh/id_rsa /home/sparkuser/.ssh/authorized_keys /home/sparkuser/.ssh/config

RUN mkdir -p /opt/spark/conf && \
    ([ -f /opt/spark/conf/spark-env.sh.template ] && cp /opt/spark/conf/spark-env.sh.template /opt/spark/conf/spark-env.sh || touch /opt/spark/conf/spark-env.sh) && \
    printf '\nexport JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64\nexport SPARK_MASTER_HOST=spark-master\nexport SPARK_MASTER_PORT=7077\nexport SPARK_WORKER_CORES=${SPARK_WORKER_CORES:-2}\nexport SPARK_WORKER_MEMORY=${SPARK_WORKER_MEMORY:-3g}\nexport PYSPARK_PYTHON=python3\n' >> /opt/spark/conf/spark-env.sh && \
    chmod +x /opt/spark/conf/spark-env.sh && \
    printf 'spark-worker1\nspark-worker2\n' > /opt/spark/conf/workers && \
    chown -R sparkuser:sparkuser /opt/spark /home/sparkuser

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 22 7077 8080 8081 4040 8888

ENTRYPOINT ["/entrypoint.sh"]
