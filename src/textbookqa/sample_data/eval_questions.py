"""Synthetic evaluation questions for the synthetic sample textbook (software testing only).

``gold_pages`` are 1-based PDF page indices of the sample PDF (printed page = PDF page - 2).
Telugu questions were written by the project author (an AI assistant) and should be reviewed by a
native Telugu speaker before being used in any publication.
Unanswerable questions deliberately include "near-domain" cases (same vocabulary, answer not in the
book) so that the abstention metrics are not trivially perfect.
"""
from __future__ import annotations

import json
from pathlib import Path

A = True
U = False

# (id, language, question, answerable, key_points, gold_pages, category, reference_answer)
_ROWS = [
    ("q01", "en", "What is cloud computing?", A, ["on-demand network access", "shared pool of configurable computing resources", "minimal management effort"], [3], "definition",
     "Cloud computing is a model that gives users convenient, on-demand network access to a shared pool of configurable computing resources that can be provisioned and released rapidly with minimal management effort."),
    ("q02", "en", "Which company launched Amazon S3 and Amazon EC2, and in which year?", A, ["Amazon Web Services", "2006"], [3], "fact",
     "Amazon Web Services launched Amazon S3 and Amazon EC2 in 2006."),
    ("q03", "en", "What are the five essential characteristics of cloud computing?", A, ["on-demand self-service", "broad network access", "resource pooling", "rapid elasticity", "measured service"], [4], "list",
     "The five essential characteristics are on-demand self-service, broad network access, resource pooling, rapid elasticity and measured service."),
    ("q04", "en", "What is meant by resource pooling in cloud computing?", A, ["multi-tenant model", "multiple consumers", "dynamically assigned"], [4], "definition",
     "Resource pooling means the provider's resources serve multiple consumers using a multi-tenant model, with resources dynamically assigned and reassigned according to demand."),
    ("q05", "en", "What is Infrastructure as a Service (IaaS)?", A, ["provider supplies virtualized compute, storage and networking", "consumer manages the operating system"], [5], "definition",
     "In IaaS the provider supplies virtualized compute, storage and networking, and the consumer manages the operating system, middleware, runtime and applications."),
    ("q06", "en", "What is the difference between IaaS, PaaS and SaaS?", A, ["IaaS provides infrastructure", "PaaS provides a platform for deploying code", "SaaS delivers complete applications"], [5, 6], "comparison",
     "IaaS provides infrastructure, PaaS provides a platform for deploying code, and SaaS delivers complete applications."),
    ("q07", "en", "Give examples of Software as a Service.", A, ["Gmail", "Salesforce", "Microsoft 365"], [6], "list",
     "Examples of SaaS include Gmail, Salesforce and Microsoft 365."),
    ("q08", "en", "What is a public cloud?", A, ["owned and operated by a cloud provider", "shared among many tenants"], [7], "definition",
     "A public cloud is owned and operated by a cloud provider and its resources are shared among many tenants."),
    ("q09", "en", "What is a hybrid cloud?", A, ["two or more distinct cloud infrastructures", "data and application portability"], [7], "definition",
     "A hybrid cloud is a composition of two or more distinct cloud infrastructures bound together by technology that enables data and application portability."),
    ("q10", "en", "What is cloud bursting?", A, ["runs in a private cloud", "overflows into a public cloud", "demand peaks"], [7], "definition",
     "In cloud bursting an application normally runs in a private cloud and overflows into a public cloud when demand peaks."),
    ("q11", "en", "What is a community cloud?", A, ["shared by several organizations", "common concerns"], [7], "definition",
     "A community cloud is shared by several organizations that have common concerns."),
    ("q12", "en", "What is a hypervisor?", A, ["software layer that creates and runs virtual machines", "allocates CPU time, memory and I/O devices"], [8], "definition",
     "A hypervisor is the software layer that creates and runs virtual machines and allocates CPU time, memory and I/O devices to each VM."),
    ("q13", "en", "What is the difference between Type 1 and Type 2 hypervisors?", A, ["Type 1 runs directly on the host hardware", "bare-metal", "Type 2 runs as an application on a host operating system"], [8], "comparison",
     "A Type 1 (bare-metal) hypervisor runs directly on the host hardware, while a Type 2 (hosted) hypervisor runs as an application on a host operating system."),
    ("q14", "en", "What is live migration of a virtual machine?", A, ["moves a running virtual machine from one physical host to another", "little or no downtime"], [9], "definition",
     "Live migration moves a running virtual machine from one physical host to another with little or no downtime."),
    ("q15", "en", "How do containers differ from virtual machines?", A, ["containers share the host kernel", "containers are lightweight", "virtual machines provide stronger isolation"], [10], "comparison",
     "Containers share the host kernel and are lightweight, while virtual machines provide stronger isolation and can run different operating systems."),
    ("q16", "en", "What is Kubernetes used for?", A, ["orchestrator", "scheduling containers", "self-healing"], [10], "definition",
     "Kubernetes is a container orchestrator that handles scheduling containers, scaling, rolling updates and self-healing."),
    ("q17", "en", "What are the three main types of cloud storage?", A, ["object storage", "block storage", "file storage"], [11], "list",
     "The three main types are object storage, block storage and file storage."),
    ("q18", "en", "What is the purpose of a content delivery network (CDN)?", A, ["caches copies of static content", "edge locations close to users", "reduces latency"], [12], "definition",
     "A CDN caches copies of static content at edge locations close to users, which reduces latency."),
    ("q19", "en", "How does a load balancer work?", A, ["distributes incoming requests across multiple servers", "health checks"], [12], "explanation",
     "A load balancer distributes incoming requests across multiple servers and performs regular health checks to stop sending traffic to failed servers."),
    ("q20", "en", "What is the difference between vertical and horizontal scaling?", A, ["vertical scaling means moving to a more powerful machine", "horizontal scaling means adding more instances"], [13], "comparison",
     "Vertical scaling means moving to a more powerful machine, while horizontal scaling means adding more instances."),
    ("q21", "en", "How is scalability different from elasticity?", A, ["scalability is the ability to handle a growing amount of work by adding resources", "elasticity is the ability to acquire and release resources automatically"], [13], "comparison",
     "Scalability is the ability to handle a growing amount of work by adding resources, while elasticity is the ability to acquire and release resources automatically as demand changes."),
    ("q22", "en", "What is the shared responsibility model?", A, ["provider is responsible for the security of the cloud", "customer is responsible for security in the cloud"], [14], "definition",
     "The provider is responsible for the security of the cloud, while the customer is responsible for security in the cloud."),
    ("q23", "en", "What is the principle of least privilege?", A, ["minimum permissions needed", "every user or service"], [14], "definition",
     "Every user or service should receive only the minimum permissions needed to perform its task."),
    ("q24", "en", "What does encryption at rest mean?", A, ["protects data stored on disks, databases and backups", "encrypted form"], [15], "definition",
     "Encryption at rest protects data stored on disks, databases and backups by keeping it in encrypted form."),
    ("q25", "en", "How much downtime per year does 99.99 percent availability allow?", A, ["52.6 minutes"], [16], "numeric",
     "An availability of 99.99 percent allows about 52.6 minutes of downtime per year."),
    ("q26", "en", "What do RPO and RTO mean in disaster recovery?", A, ["recovery point objective is the maximum amount of data loss measured in time", "recovery time objective is the maximum time the service can be down"], [16], "definition",
     "RPO is the maximum amount of data loss, measured in time, that the business can tolerate; RTO is the maximum time the service can be down before it must be restored."),
    ("q27", "en", "What are spot instances?", A, ["spare provider capacity", "deep discounts", "reclaim them at short notice"], [17], "definition",
     "Spot instances use spare provider capacity at deep discounts, but the provider can reclaim them at short notice."),
    ("q28", "en", "What is a cold start in serverless computing?", A, ["extra delay", "new execution environment"], [18], "definition",
     "A cold start is the extra delay when the platform must create a new execution environment before running a function that has not been used recently."),
    ("q29", "en", "What are the six Rs of cloud migration?", A, ["rehost", "replatform", "repurchase", "refactor", "retire", "retain"], [19], "list",
     "The six Rs are rehost, replatform, repurchase, refactor, retire and retain."),
    ("q30", "en", "What is vendor lock-in?", A, ["dependent on one provider's proprietary services", "costly or technically difficult"], [20], "definition",
     "Vendor lock-in occurs when an organization is so dependent on one provider's proprietary services that moving to another provider would be costly or technically difficult."),
    ("q31", "en", "What is edge computing?", A, ["processing data close to where it is produced"], [20], "definition",
     "Edge computing processes data close to where it is produced and sends only summaries to the central cloud."),
    # ---- Telugu (answerable)
    ("t01", "te", "క్లౌడ్ కంప్యూటింగ్ అంటే ఏమిటి?", A, ["on-demand network access", "shared pool of configurable computing resources", "minimal management effort"], [3], "definition",
     "Cloud computing is a model that gives on-demand network access to a shared pool of configurable computing resources with minimal management effort."),
    ("t02", "te", "క్లౌడ్ కంప్యూటింగ్ యొక్క ఐదు ముఖ్యమైన లక్షణాలు ఏవి?", A, ["on-demand self-service", "broad network access", "resource pooling", "rapid elasticity", "measured service"], [4], "list",
     "The five essential characteristics are on-demand self-service, broad network access, resource pooling, rapid elasticity and measured service."),
    ("t03", "te", "హైపర్‌వైజర్ అంటే ఏమిటి?", A, ["software layer that creates and runs virtual machines", "allocates CPU time, memory and I/O devices"], [8], "definition",
     "A hypervisor is the software layer that creates and runs virtual machines."),
    ("t04", "te", "లోడ్ బ్యాలెన్సింగ్ ఎలా పనిచేస్తుంది?", A, ["distributes incoming requests across multiple servers", "health checks"], [12], "explanation",
     "A load balancer distributes incoming requests across multiple servers and performs health checks."),
    ("t05", "te", "ప్రైవేట్ క్లౌడ్ మరియు పబ్లిక్ క్లౌడ్ మధ్య తేడా ఏమిటి?", A, ["private cloud is provisioned for exclusive use by a single organization", "public cloud is owned and operated by a cloud provider"], [7], "comparison",
     "A private cloud is provisioned for exclusive use by a single organization; a public cloud is owned and operated by a cloud provider and shared among many tenants."),
    ("t06", "te", "IaaS, PaaS, SaaS మధ్య తేడా ఏమిటి?", A, ["IaaS provides infrastructure", "PaaS provides a platform for deploying code", "SaaS delivers complete applications"], [5, 6], "comparison",
     "IaaS provides infrastructure, PaaS provides a platform for deploying code, and SaaS delivers complete applications."),
    ("t07", "te", "సర్వర్‌లెస్ కంప్యూటింగ్ అంటే ఏమిటి?", A, ["run code without provisioning or managing servers", "Function as a Service"], [18], "definition",
     "Serverless computing lets developers run code without provisioning or managing servers; the most common form is Function as a Service."),
    ("t08", "te", "కంటైనర్లు మరియు వర్చువల్ మెషిన్ల మధ్య తేడా ఏమిటి?", A, ["containers share the host kernel", "containers are lightweight", "virtual machines provide stronger isolation"], [10], "comparison",
     "Containers share the host kernel and are lightweight; virtual machines provide stronger isolation."),
    # ---- unanswerable (English)
    ("u01", "en", "What is quantum computing and how do qubits work?", U, [], [], "out-of-domain", ""),
    ("u02", "en", "Explain how blockchain consensus algorithms such as proof of work operate.", U, [], [], "out-of-domain", ""),
    ("u03", "en", "What is the current share price of Amazon?", U, [], [], "near-domain-hard", ""),
    ("u04", "en", "Who won the 2018 FIFA World Cup?", U, [], [], "out-of-domain", ""),
    ("u05", "en", "How do I configure a Kubernetes ingress controller with NGINX?", U, [], [], "near-domain", ""),
    ("u06", "en", "What is the monthly price of an AWS EC2 t3.micro instance in the Mumbai region?", U, [], [], "near-domain-hard", ""),
    ("u07", "en", "Who is the current CEO of Google Cloud?", U, [], [], "near-domain-hard", ""),
    ("u08", "en", "What was the total revenue of the cloud computing industry in 2023?", U, [], [], "near-domain-hard", ""),
    ("u09", "en", "Describe the history of cloud computing adoption in Japan.", U, [], [], "near-domain-hard", ""),
    ("u10", "en", "Which hypervisor does Amazon use on Graviton processors?", U, [], [], "near-domain-hard", ""),
    # ---- unanswerable (Telugu)
    ("tu01", "te", "క్వాంటం కంప్యూటింగ్‌లో క్యూబిట్ అంటే ఏమిటి?", U, [], [], "out-of-domain", ""),
    ("tu02", "te", "బ్లాక్‌చైన్ ఎలా పనిచేస్తుంది?", U, [], [], "out-of-domain", ""),
    ("tu03", "te", "అమెజాన్ షేర్ ధర ఎంత?", U, [], [], "near-domain-hard", ""),
]


def build_questions() -> list[dict]:
    return [
        {"id": i, "language": lang, "question": q, "answerable": ans, "reference_answer": ref, "key_points": kp, "gold_pages": gp, "category": cat}
        for (i, lang, q, ans, kp, gp, cat, ref) in _ROWS
    ]


def build_dataset_dict() -> dict:
    return {
        "dataset_name": "synthetic_sample_cloud_computing",
        "dataset_type": "synthetic_sample",
        "textbook": "sample_cloud_computing.pdf",
        "description": "SYNTHETIC questions for the SYNTHETIC sample textbook. For software testing only - not a research benchmark. "
                       "gold_pages are 1-based PDF page indices. Telugu questions need native-speaker review.",
        "questions": build_questions(),
    }


def write_dataset(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(build_dataset_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return p
