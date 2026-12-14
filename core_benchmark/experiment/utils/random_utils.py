from typing import Type
import dspy

def get_first_signature_output_field(instance):
    for name, attr in instance.__class__.__dict__.items():
        return name, getattr(instance, name)
    # Should never reach here if there is always one output field
    raise ValueError("No OutputField found in instance.")

def get_output_field_name(signature_class):
    """Get the name of the output field from a dspy signature class."""
    for name, attr in signature_class.__dict__.items():
        if isinstance(attr, dspy.OutputField):
            return name
    raise ValueError("No OutputField found in signature.")



    
    