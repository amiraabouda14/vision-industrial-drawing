"""Configuration handling utilities."""

import yaml
from typing import Dict, Any


class ConfigHandler:
    """Load and manage configuration files."""
    
    @staticmethod
    def load_config(path: str) -> Dict[str, Any]:
        """
        Load YAML configuration file.
        
        Args:
            path: Path to configuration file
            
        Returns:
            Configuration dictionary
        """
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    @staticmethod
    def save_config(config: Dict[str, Any], path: str) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            config: Configuration dictionary
            path: Path to save configuration
        """
        with open(path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
    
    @staticmethod
    def update_config(config: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
        """
        Update configuration with new values.
        
        Args:
            config: Base configuration
            updates: Dictionary of updates
            
        Returns:
            Updated configuration
        """
        config.update(updates)
        return config
