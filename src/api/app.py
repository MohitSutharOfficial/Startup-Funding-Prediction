"""FastAPI application factory and configuration."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from .routes import router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="FundingSignal API",
        description="Startup funding trajectory prediction API",
        version="0.1.0"
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routes
    app.include_router(router, prefix="/api", tags=["predictions"])
    
    @app.get("/")
    async def root():
        """Root endpoint with API documentation link."""
        return {
            "message": "FundingSignal API",
            "docs": "/docs",
            "version": "0.1.0"
        }
    
    logger.info("FastAPI app initialized")
    
    return app


# Create app instance
app = create_app()
