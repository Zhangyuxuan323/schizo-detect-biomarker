#!/bin/bash

echo "🔄 Replacing main branch with new production code..."
echo ""

# Stage all deletions
echo "📝 Staging deleted files..."
git add -u

# Stage all new files
echo "📝 Staging new files..."
git add .

# Show what will be committed
echo ""
echo "📊 Files to be committed:"
git status --short

echo ""
read -p "⚠️  This will REPLACE the old main branch. Continue? (y/N): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "✅ Committing changes..."
    git commit -m "refactor: Complete rewrite with Docker deployment

- Added Docker containerization (backend + frontend)
- Implemented React frontend with progress tracking
- Reorganized code structure (src/, configs/, models/)
- Added comprehensive documentation (DOCKER_DEPLOYMENT.md)
- Removed old experimental notebooks
- Added .gitignore for clean repository
- Production-ready deployment with docker-compose"
    
    echo ""
    echo "✅ Commit created successfully!"
    echo ""
    echo "📤 Ready to push to remote. Run one of these commands:"
    echo ""
    echo "   # Option 1: Regular push (may require force if conflicts)"
    echo "   git push origin main"
    echo ""
    echo "   # Option 2: Force push (replaces remote main completely)"
    echo "   git push origin main --force"
    echo ""
    echo "⚠️  WARNING: --force will overwrite remote main branch!"
else
    echo "❌ Cancelled. No changes committed."
fi
