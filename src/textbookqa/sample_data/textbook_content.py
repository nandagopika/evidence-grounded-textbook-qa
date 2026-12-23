"""Synthetic sample textbook: *Cloud Computing: Principles and Practice (Sample Edition)*.

This text was written for **software testing only**. It is NOT a real textbook and must not be
used to report research results. Each element of ``PAGES`` is one PDF page (starting at PDF page
3; page 1 is the cover and page 2 the table of contents), and each page is a list of
``(kind, text)`` items where kind is ``h1``, ``h2`` or ``p``.
"""

BOOK_TITLE = "Cloud Computing: Principles and Practice"
BOOK_SUBTITLE = "Sample Edition (Synthetic Text for Software Testing)"
RUNNING_HEADER = "Synthetic sample textbook - for software testing only"
FIRST_CONTENT_PDF_PAGE = 3  # printed page number 1

PAGES = [
    # ---------------------------------------------------------------- PDF page 3 (printed 1)
    [
        ("h1", "Chapter 1: Introduction to Cloud Computing"),
        ("p", "Cloud computing is a model for delivering computing resources over the internet on demand. It gives users convenient, on-demand network access to a shared pool of configurable computing resources, such as servers, storage, networks, applications and services, which can be provisioned and released rapidly with minimal management effort or service provider interaction. This description is based on the definition published by the U.S. National Institute of Standards and Technology (NIST) and is the one most textbooks follow."),
        ("p", "Instead of buying and maintaining their own hardware, organizations rent capacity from a cloud provider and pay only for what they use. A start-up can therefore launch a global web application in a few hours, and a university can run a large simulation for a weekend without owning a cluster."),
        ("h2", "1.1 A Short History"),
        ("p", "The ideas behind the cloud grew over several decades. Time-sharing on mainframes in the 1960s allowed many users to share one expensive computer. Cluster and grid computing in the 1990s connected many machines to solve large problems. Utility computing proposed that computing power should be metered and billed like electricity. In 2006, Amazon Web Services launched Amazon S3 for storage and Amazon EC2 for virtual servers, which made rented infrastructure widely available. Google App Engine followed in 2008, and Microsoft Azure became generally available in 2010."),
        ("h2", "1.2 Why Organizations Adopt the Cloud"),
        ("p", "The main motivations are lower up-front capital expenditure, faster deployment of new services, the ability to scale with demand, access to data centers around the world, and the shift of routine maintenance to the provider. Against these benefits stand concerns about security, compliance, vendor lock-in and dependence on network connectivity, which are discussed in later chapters."),
    ],
    # ---------------------------------------------------------------- PDF page 4 (printed 2)
    [
        ("h1", "Chapter 2: Essential Characteristics of Cloud Computing"),
        ("p", "NIST identifies five essential characteristics that distinguish a cloud service from conventional hosting. A service that lacks them is usually not considered true cloud computing."),
        ("h2", "2.1 The Five Characteristics"),
        ("p", "On-demand self-service: a consumer can provision computing capability, such as server time or network storage, automatically without requiring human interaction with the provider."),
        ("p", "Broad network access: capabilities are available over the network and are accessed through standard mechanisms that support use from phones, tablets, laptops and workstations."),
        ("p", "Resource pooling: the provider's resources are pooled to serve multiple consumers using a multi-tenant model, with physical and virtual resources dynamically assigned and reassigned according to demand. Customers generally have no control over the exact physical location of the resources."),
        ("p", "Rapid elasticity: capabilities can be provisioned and released quickly, in some cases automatically, to scale outward and inward with demand. To the consumer, the available capacity often appears to be unlimited."),
        ("p", "Measured service: cloud systems automatically control and optimize resource use by metering at a level appropriate to the service, such as storage, processing or active user accounts. Usage can be monitored, controlled and reported, which provides transparency for both the provider and the consumer."),
        ("p", "Together, these characteristics explain why cloud services can be shared by thousands of customers while each customer sees an apparently dedicated and endlessly flexible environment."),
    ],
    # ---------------------------------------------------------------- PDF page 5 (printed 3)
    [
        ("h1", "Chapter 3: Cloud Service Models"),
        ("p", "Cloud services are commonly grouped into three service models: Infrastructure as a Service (IaaS), Platform as a Service (PaaS) and Software as a Service (SaaS). The models differ in how much of the technology stack the provider manages and how much the customer controls."),
        ("h2", "3.1 Infrastructure as a Service (IaaS)"),
        ("p", "In IaaS the provider supplies virtualized compute, storage and networking. The consumer can deploy and run arbitrary software, including operating systems and applications, and therefore manages the operating system, middleware, runtime and applications, while the provider manages the physical data center, servers and the virtualization layer. Typical examples are Amazon EC2, Microsoft Azure Virtual Machines and Google Compute Engine. IaaS suits workloads that need full control, such as custom server software, test environments and large-scale data processing."),
        ("h2", "3.2 Platform as a Service (PaaS)"),
        ("p", "PaaS gives developers a managed platform for building and deploying applications without handling servers, operating systems or runtime upgrades. The provider manages the infrastructure, operating system and runtime environment, and the consumer controls only the deployed application code and its configuration. Examples include Google App Engine, AWS Elastic Beanstalk and Heroku. PaaS shortens development time but limits the choice of languages, libraries and configuration options to those that the platform supports."),
    ],
    # ---------------------------------------------------------------- PDF page 6 (printed 4)
    [
        ("h2", "3.3 Software as a Service (SaaS)"),
        ("p", "SaaS delivers a complete application to end users over the internet, usually through a web browser or a thin client. The provider manages everything from the hardware up to the application, and users simply use the software. Examples include Gmail, Salesforce and Microsoft 365. Customers pay a subscription and receive updates automatically, but they have very little control over features and data handling."),
        ("h2", "3.4 Comparing the Three Models"),
        ("p", "A useful way to compare the models is to ask who is responsible for each layer. With IaaS the customer manages the most layers and has the most control; with PaaS the customer manages only applications and data; with SaaS the provider manages nearly everything. In short, IaaS provides infrastructure, PaaS provides a platform for deploying code, and SaaS delivers complete applications. Choosing a model is a trade-off between control and convenience."),
        ("h2", "3.5 Function as a Service"),
        ("p", "A newer model, Function as a Service (FaaS), extends the platform idea by letting developers deploy individual functions that run in response to events. It is described in the chapter on serverless computing."),
    ],
    # ---------------------------------------------------------------- PDF page 7 (printed 5)
    [
        ("h1", "Chapter 4: Cloud Deployment Models"),
        ("p", "Deployment models describe who owns and operates the cloud and who may use it."),
        ("h2", "4.1 Public Cloud"),
        ("p", "A public cloud is owned and operated by a cloud provider and made available to the general public or to a large group of customers over the internet. Resources are shared among many tenants, which lowers cost and gives near-unlimited scale. Amazon Web Services, Microsoft Azure and Google Cloud are the best-known public clouds."),
        ("h2", "4.2 Private Cloud"),
        ("p", "A private cloud is provisioned for exclusive use by a single organization. It may be owned and operated by the organization itself on its premises, or hosted by a third party. A private cloud offers greater control over security and compliance, but the organization carries the cost of buying and running the infrastructure."),
        ("h2", "4.3 Community Cloud"),
        ("p", "A community cloud is shared by several organizations that have common concerns, such as security requirements, policy or compliance obligations. For example, a group of government agencies or universities may build one community cloud. It may be managed by the organizations or by a third party."),
        ("h2", "4.4 Hybrid Cloud"),
        ("p", "A hybrid cloud is a composition of two or more distinct cloud infrastructures, such as private and public, that remain separate entities but are bound together by standardized or proprietary technology that enables data and application portability. A common pattern is cloud bursting, in which an application normally runs in a private cloud and overflows into a public cloud when demand peaks. Organizations that use services from several different public providers are said to follow a multi-cloud strategy."),
    ],
    # ---------------------------------------------------------------- PDF page 8 (printed 6)
    [
        ("h1", "Chapter 5: Virtualization and Hypervisors"),
        ("p", "Virtualization is the technology that makes the cloud economical. It abstracts physical hardware, such as processors, memory, storage and network cards, so that one physical machine can host several isolated virtual machines (VMs). Each VM runs its own guest operating system and behaves like an independent computer."),
        ("h2", "5.1 The Hypervisor"),
        ("p", "A hypervisor, also called a virtual machine monitor (VMM), is the software layer that creates and runs virtual machines. It allocates CPU time, memory and I/O devices to each VM and keeps the VMs isolated from one another. Modern processors include hardware support for virtualization, such as Intel VT-x and AMD-V, which reduces overhead."),
        ("h2", "5.2 Type 1 and Type 2 Hypervisors"),
        ("p", "A Type 1 hypervisor, also called a bare-metal hypervisor, runs directly on the host hardware without a general-purpose operating system underneath. Examples are KVM, Xen, VMware ESXi and Microsoft Hyper-V. Because there is no extra layer, Type 1 hypervisors offer better performance and are used in cloud data centers. A Type 2 hypervisor, also called a hosted hypervisor, runs as an application on top of a conventional host operating system. Examples are Oracle VirtualBox and VMware Workstation. Type 2 hypervisors are easy to install and are popular on personal computers for development and learning, but they add overhead."),
    ],
    # ---------------------------------------------------------------- PDF page 9 (printed 7)
    [
        ("h2", "5.3 Benefits of Virtualization"),
        ("p", "Virtualization allows server consolidation: many lightly used physical servers can be replaced by fewer hosts running many VMs, which raises hardware utilization and reduces power and space costs. VMs are isolated, so a failure or security problem in one VM does not directly affect others. Snapshots capture the state of a VM so that it can be restored later, and new VMs can be created from templates in minutes."),
        ("h2", "5.4 Live Migration"),
        ("p", "Live migration moves a running virtual machine from one physical host to another with little or no downtime. The hypervisor copies the VM's memory pages to the destination while the VM keeps running, then briefly pauses it to transfer the final state and resumes it on the new host. Providers use live migration to balance load, to evacuate a host before maintenance and to react to hardware warnings without interrupting customers."),
        ("h2", "5.5 Types of Virtualization"),
        ("p", "Besides server virtualization, there is storage virtualization, which pools physical disks into logical volumes; network virtualization, which creates virtual networks on top of physical switches; and desktop virtualization, which delivers a user's desktop environment from a central server."),
        ("h2", "5.6 Limitations"),
        ("p", "Virtualization is not free. The hypervisor consumes some CPU and memory, and VMs sharing a host can interfere with one another, a problem known as the noisy neighbour effect."),
    ],
    # ---------------------------------------------------------------- PDF page 10 (printed 8)
    [
        ("h1", "Chapter 6: Containers and Orchestration"),
        ("p", "A container packages an application together with its libraries and dependencies into a single portable unit. Unlike a virtual machine, a container does not include a full guest operating system. Containers share the kernel of the host operating system and are isolated from each other using Linux features such as namespaces and control groups (cgroups)."),
        ("h2", "6.1 Containers Compared with Virtual Machines"),
        ("p", "Because containers share the host kernel, they are lightweight: images are typically measured in megabytes rather than gigabytes, and containers start in seconds rather than minutes. A single host can therefore run many more containers than virtual machines. The trade-off is weaker isolation, since a flaw in the shared kernel can affect every container on the host. Virtual machines provide stronger isolation and can run different operating systems, while containers give higher density and faster deployment."),
        ("h2", "6.2 Docker and Images"),
        ("p", "Docker made containers popular by providing a simple way to build, ship and run them. A container image is built from layers and is immutable; running the same image on a laptop, a test server and a production cluster gives the same behaviour."),
        ("h2", "6.3 Orchestration with Kubernetes"),
        ("p", "When an application consists of many containers, a container orchestrator is needed to manage them. Kubernetes is the most widely used orchestrator. It handles scheduling containers onto nodes, scaling the number of replicas up and down, rolling updates and self-healing, which restarts failed containers automatically. The smallest deployable unit in Kubernetes is the pod, which contains one or more tightly coupled containers."),
    ],
    # ---------------------------------------------------------------- PDF page 11 (printed 9)
    [
        ("h1", "Chapter 7: Cloud Storage"),
        ("p", "Cloud providers offer three main types of storage, each suited to different workloads: object storage, block storage and file storage."),
        ("h2", "7.1 Object Storage"),
        ("p", "Object storage keeps data as objects, each consisting of the data, metadata and a unique identifier, in a flat namespace. Objects are accessed through HTTP APIs. Services such as Amazon S3 scale to enormous sizes at low cost, which makes object storage well suited to backups, archives, media files and data lakes. Objects are usually replaced as a whole rather than edited in place."),
        ("h2", "7.2 Block Storage"),
        ("p", "Block storage presents raw storage volumes made of fixed-size blocks that are attached to a virtual machine and formatted with a file system. It offers low latency and high performance, so it is the usual choice for databases and boot disks. Amazon EBS is a typical example."),
        ("h2", "7.3 File Storage"),
        ("p", "File storage provides a shared hierarchical file system that many servers can mount at the same time using protocols such as NFS or SMB. Amazon EFS is an example. It suits content management systems and shared home directories."),
        ("h2", "7.4 Durability and Storage Tiers"),
        ("p", "Providers achieve high durability by replicating data across multiple devices and availability zones, and some use erasure coding, which splits data into fragments plus parity so that lost fragments can be rebuilt with less storage overhead than full copies. Data can be placed in hot, cool or archive tiers: hot storage is the most expensive but fastest to access, while archive storage is cheapest but may take hours to retrieve."),
    ],
    # ---------------------------------------------------------------- PDF page 12 (printed 10)
    [
        ("h1", "Chapter 8: Cloud Networking and Load Balancing"),
        ("p", "Cloud networks are software-defined. A virtual private cloud (VPC) is a logically isolated section of a provider's network in which a customer defines IP address ranges, subnets, route tables and gateways. Security groups and network access control lists act as virtual firewalls."),
        ("h2", "8.1 Load Balancing"),
        ("p", "A load balancer distributes incoming requests across multiple servers so that no single server is overwhelmed, which improves both performance and availability. Common algorithms include round robin, which sends requests to servers in turn; least connections, which chooses the server with the fewest active connections; and IP hash, which maps a client address to a particular server. The load balancer performs regular health checks and stops sending traffic to servers that fail them. Layer 4 load balancers route on IP address and port, while Layer 7 load balancers can route on HTTP content such as the URL path."),
        ("h2", "8.2 Content Delivery Networks"),
        ("p", "A content delivery network (CDN) caches copies of static content, such as images, videos and scripts, at edge locations close to users. Serving a request from a nearby edge location reduces latency, lowers the load on the origin server and absorbs traffic spikes."),
    ],
    # ---------------------------------------------------------------- PDF page 13 (printed 11)
    [
        ("h1", "Chapter 9: Scalability and Elasticity"),
        ("p", "Scalability is the ability of a system to handle a growing amount of work by adding resources. Elasticity is the ability to acquire and release resources automatically as demand changes, so that capacity closely follows the workload. A system can be scalable without being elastic, for example when an administrator must add servers by hand; a cloud service is expected to be both."),
        ("h2", "9.1 Vertical and Horizontal Scaling"),
        ("p", "Vertical scaling, or scaling up, means moving to a more powerful machine with more CPU or memory. It is simple because the application does not change, but it is limited by the largest available machine and often requires a restart. Horizontal scaling, or scaling out, means adding more instances and spreading the load among them. It has no practical upper limit and improves fault tolerance, but the application should be designed to be stateless and a load balancer is needed."),
        ("h2", "9.2 Auto Scaling"),
        ("p", "Auto scaling adds or removes instances automatically according to policies. Target tracking keeps a metric such as average CPU utilization near a chosen value, for example 60 percent. Step scaling reacts in stages to larger alarms. Scheduled scaling adds capacity at known busy times, and predictive scaling uses historical patterns to scale in advance. A cooldown period prevents the system from adding and removing instances too rapidly. Auto scaling avoids both over-provisioning, which wastes money, and under-provisioning, which hurts performance."),
    ],
    # ---------------------------------------------------------------- PDF page 14 (printed 12)
    [
        ("h1", "Chapter 10: Cloud Security"),
        ("p", "Security in the cloud is a joint effort between the provider and the customer, formalized in the shared responsibility model."),
        ("h2", "10.1 The Shared Responsibility Model"),
        ("p", "Under the shared responsibility model the provider is responsible for the security of the cloud, meaning the physical data centers, hardware, networking and the virtualization layer. The customer is responsible for security in the cloud, meaning their data, user accounts and access, operating system patches on IaaS, and the configuration of services. The boundary moves with the service model: in IaaS the customer secures the most layers, while in SaaS the provider secures nearly all of the stack and the customer remains responsible mainly for their data and user access."),
        ("h2", "10.2 Identity and Access Management"),
        ("p", "Identity and access management (IAM) controls who can do what. Users, groups and roles are granted permissions through policies. The principle of least privilege says that every user or service should receive only the minimum permissions needed to perform its task. Multi-factor authentication (MFA) adds a second proof of identity, such as a code from a phone, and greatly reduces the risk of stolen passwords."),
    ],
    # ---------------------------------------------------------------- PDF page 15 (printed 13)
    [
        ("h2", "10.3 Encryption"),
        ("p", "Encryption at rest protects data stored on disks, databases and backups by keeping it in encrypted form, commonly with the AES-256 algorithm. Encryption in transit protects data moving across networks by using TLS. Keys are managed by a key management service, and customers who need more control can use customer-managed keys."),
        ("h2", "10.4 Common Threats"),
        ("p", "The most frequent cause of cloud data breaches is misconfiguration, such as a storage bucket left open to the public, rather than a failure of the provider's infrastructure. Other threats include compromised credentials, insecure interfaces and insider threats. In a multi-tenant environment, strong isolation between tenants is essential."),
        ("h2", "10.5 Compliance and Data Protection"),
        ("p", "Organizations must also satisfy regulations that apply to their data. Examples include the GDPR in the European Union, HIPAA for health data in the United States and the ISO 27001 standard for information security management. In India, the Digital Personal Data Protection Act, 2023 governs the processing of digital personal data. Many providers publish compliance reports and allow customers to choose the region where their data is stored."),
    ],
    # ---------------------------------------------------------------- PDF page 16 (printed 14)
    [
        ("h1", "Chapter 11: Availability, Reliability and Service Level Agreements"),
        ("p", "A service level agreement (SLA) is a contract between provider and customer that states the level of service the provider promises, such as monthly uptime percentage, and the remedy if it is missed, usually service credits. Availability is commonly expressed in nines."),
        ("h2", "11.1 Availability Targets"),
        ("p", "An availability of 99 percent allows about 3.65 days of downtime per year. An availability of 99.9 percent allows about 8.76 hours per year. An availability of 99.99 percent allows about 52.6 minutes per year, and 99.999 percent allows only about 5.26 minutes per year. Each additional nine is much harder and more expensive to achieve."),
        ("h2", "11.2 Regions and Availability Zones"),
        ("p", "A region is a geographic area containing several availability zones (AZs). An availability zone is one or more isolated data centers with independent power, cooling and networking. Deploying an application across multiple availability zones allows it to survive the loss of an entire data center, which is the basis of fault tolerance in the cloud."),
        ("h2", "11.3 Disaster Recovery"),
        ("p", "Disaster recovery planning uses two key measures. The recovery point objective (RPO) is the maximum amount of data loss, measured in time, that the business can tolerate. The recovery time objective (RTO) is the maximum time the service can be down before it must be restored. Strategies range from backup and restore, which is cheapest but slowest, through pilot light and warm standby, to active-active deployment in several regions, which is fastest and most expensive."),
    ],
    # ---------------------------------------------------------------- PDF page 17 (printed 15)
    [
        ("h1", "Chapter 12: Cloud Pricing and Cost Management"),
        ("p", "The cloud changes spending from capital expenditure (CapEx), where hardware is bought up front, to operational expenditure (OpEx), where resources are paid for as they are used."),
        ("h2", "12.1 Pricing Models"),
        ("p", "With pay-as-you-go or on-demand pricing the customer pays per second, minute or hour with no commitment. Reserved instances and savings plans give a significant discount in exchange for committing to a certain level of use for one or three years. Spot instances, also called preemptible instances, use spare provider capacity at deep discounts, but the provider can reclaim them at short notice, so they suit fault-tolerant batch jobs. Most providers also offer free tiers for learning and small workloads."),
        ("h2", "12.2 Hidden Costs"),
        ("p", "Data transfer into the cloud is usually free, but data egress, meaning transfer out of the provider's network, is charged per gigabyte. Other costs include inter-region traffic, premium support, and idle resources that are forgotten."),
        ("h2", "12.3 Managing Cost"),
        ("p", "Total cost of ownership (TCO) analysis compares the full cost of on-premises and cloud options, including staff, power, space and hardware refresh. The discipline of FinOps brings finance and engineering together to control spending through tagging of resources, budgets and alerts, and rightsizing, which means matching instance sizes to actual needs."),
    ],
    # ---------------------------------------------------------------- PDF page 18 (printed 16)
    [
        ("h1", "Chapter 13: Serverless Computing"),
        ("p", "Serverless computing lets developers run code without provisioning or managing servers. The most common form is Function as a Service (FaaS), in which small functions are executed in response to events. Examples are AWS Lambda, Azure Functions and Google Cloud Functions. Servers still exist, but the provider handles them completely."),
        ("h2", "13.1 How It Works"),
        ("p", "A function is triggered by an event, such as an HTTP request, a file upload or a message arriving in a queue. The platform starts an execution environment, runs the function and bills only for the execution time and memory used. The platform scales automatically, including down to zero when there is no traffic."),
        ("h2", "13.2 Cold Starts"),
        ("p", "A cold start is the extra delay that occurs when the platform must create a new execution environment, load the code and initialize the runtime before running a function that has not been used recently. Cold starts can add from tens of milliseconds to several seconds of latency, which matters for interactive applications. Keeping functions warm or using provisioned concurrency reduces the effect."),
        ("h2", "13.3 Advantages and Limits"),
        ("p", "Serverless removes server administration, scales automatically and has no cost for idle time. Its limits include a maximum execution time per invocation, for example 15 minutes on AWS Lambda, stateless execution, difficulty of debugging and a tendency toward vendor lock-in. Backend as a Service (BaaS), such as Firebase, provides ready-made services like authentication and databases that complement functions."),
    ],
    # ---------------------------------------------------------------- PDF page 19 (printed 17)
    [
        ("h1", "Chapter 14: Cloud Migration Strategies"),
        ("p", "Moving existing applications to the cloud requires choosing a strategy for each one. Migration guides commonly describe six strategies, known as the six Rs."),
        ("h2", "14.1 The Six Rs"),
        ("p", "Rehost, often called lift and shift, moves an application to the cloud without changes. Replatform, or lift, tinker and shift, makes a few optimizations, such as moving a database to a managed database service, without changing the core architecture. Repurchase replaces the application with a SaaS product. Refactor, also called re-architect, redesigns the application to use cloud-native features such as microservices and serverless functions; it costs the most but yields the greatest long-term benefit. Retire switches off applications that are no longer needed. Retain keeps an application on premises for now, for example because of regulatory limits or a recent investment."),
        ("h2", "14.2 The Migration Process"),
        ("p", "A typical process has four stages: assess the current portfolio and dependencies, plan the target architecture and the sequence of moves, migrate the workloads and data, and finally optimize for cost and performance. For very large datasets, providers offer physical transfer devices, such as AWS Snowball, because shipping disks can be faster than sending terabytes over a network."),
    ],
    # ---------------------------------------------------------------- PDF page 20 (printed 18)
    [
        ("h1", "Chapter 15: Challenges and Future Directions"),
        ("h2", "15.1 Vendor Lock-in"),
        ("p", "Vendor lock-in occurs when an organization becomes so dependent on one provider's proprietary services and APIs that moving to another provider would be costly or technically difficult. Egress charges and differences in data formats add to the switching cost. Using open standards, containers and multi-cloud designs reduces lock-in."),
        ("h2", "15.2 Data Sovereignty and Compliance"),
        ("p", "Data sovereignty is the principle that data is subject to the laws of the country where it is stored. Regulations may restrict moving personal data across borders, so customers must choose regions carefully."),
        ("h2", "15.3 Latency and Edge Computing"),
        ("p", "Applications such as industrial control, augmented reality and autonomous vehicles need very low latency that distant data centers cannot provide. Edge computing addresses this by processing data close to where it is produced, on devices or in small local data centers, and sending only summaries to the central cloud."),
        ("h2", "15.4 Other Challenges and Trends"),
        ("p", "Other challenges include outages that affect many customers at once, a shortage of cloud skills and cost overruns. Current trends include multi-cloud strategies, specialized hardware such as GPUs for artificial intelligence workloads, and a focus on sustainability, since data centers consume large amounts of energy."),
    ],
]

# Table of contents entries: (title, printed page)
TOC = [
    ("Chapter 1: Introduction to Cloud Computing", 1),
    ("Chapter 2: Essential Characteristics of Cloud Computing", 2),
    ("Chapter 3: Cloud Service Models", 3),
    ("Chapter 4: Cloud Deployment Models", 5),
    ("Chapter 5: Virtualization and Hypervisors", 6),
    ("Chapter 6: Containers and Orchestration", 8),
    ("Chapter 7: Cloud Storage", 9),
    ("Chapter 8: Cloud Networking and Load Balancing", 10),
    ("Chapter 9: Scalability and Elasticity", 11),
    ("Chapter 10: Cloud Security", 12),
    ("Chapter 11: Availability, Reliability and Service Level Agreements", 14),
    ("Chapter 12: Cloud Pricing and Cost Management", 15),
    ("Chapter 13: Serverless Computing", 16),
    ("Chapter 14: Cloud Migration Strategies", 17),
    ("Chapter 15: Challenges and Future Directions", 18),
]
