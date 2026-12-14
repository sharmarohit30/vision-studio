# Deployment

The repository and the running website are separate deliverables. Do not describe a source upload as a live model deployment.

## Hugging Face Docker Space

1. Sign in and create a Space using the Docker SDK. Choose public visibility if desired.
2. Copy this repository's files to the Space. The README metadata declares Docker and port 7860.
3. Let the container build. Inspect logs and `/api/health`.
4. Run real images through classification, detection and segmentation. First use downloads pretrained weights; internet access and sufficient RAM/storage are required.
5. Check transparent PNG, mask download, background upload, no-detection results, invalid images and phone layout.

The Docker image uses CPU inference and one worker. For persistent model cache or GPU hardware, configure the hosting service separately. Do not select paid hardware without agreeing a budget. Never place tokens in Git. Dataset training should run separately from the public web process.

## Container locally

```bash
docker build -t vision-studio .
docker run --rm -p 7860:7860 vision-studio
```

## Public deployment limits

The application bounds decoded image size and inference concurrency. Production hosting should also enforce an HTTP request-body limit (for example 26 MB), request rate limits, timeouts and resource quotas at the proxy. Application file-size checks occur after multipart parsing, so they alone do not bound inbound request storage. Images are not deliberately persisted by the app; multipart uploads may spool to temporary files and hosting infrastructure may maintain logs. Use one worker to avoid duplicating models in memory.

## Contributions

Use meaningful feature commits, test changes, dataset documentation and measured experiment reports. Keep author email associated with your GitHub account. Commits are currently dated normally; there is no artificial backdating or empty-commit generation. Multiple commits on one day do not create contributions on other days.
