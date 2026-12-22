"""WTForms definitions for the screening demonstration.

Measurement ranges are enforced by ``PredictionService`` using the bounds stored
in the model metadata, so retraining cannot leave the form out of sync.
"""

from flask_wtf import FlaskForm
from wtforms import FloatField, StringField, SubmitField
from wtforms.validators import DataRequired, Email, Length, Optional


class ServiceForm(FlaskForm):
    name = StringField("Name", validators=[DataRequired(), Length(max=100)])
    email = StringField("Email", validators=[Optional(), Email(), Length(max=254)])
    postalcode = StringField(
        "Postal Code / ZIP", validators=[DataRequired(), Length(min=3, max=12)]
    )
    radius = FloatField("Mean radius", validators=[DataRequired()])
    texture = FloatField("Mean texture", validators=[DataRequired()])
    perimeter = FloatField("Mean perimeter", validators=[DataRequired()])
    submit = SubmitField("Analyze")
